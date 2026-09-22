# Phase 1 — Data layer

**Date:** 2026-09-22 · **Status:** complete; re-verified against the real MIMIC demo

---

## What this phase was for

Get every dataset into **one record format**, and turn a record into the text the
model will read — with a clean switch for the with-vitals / without-vitals ablation
that RQ1 is built on.

---

## What was built

| File | What it does |
|---|---|
| `src/gramsaathi/core/labels.py` | `Colour` enum and `more_severe()`. The GREEN < YELLOW < RED ordering that Hard Rules 2 and 3 are defined in terms of. |
| `src/gramsaathi/data/schema.py` | `PatientRecord` + `Vitals`. Every optional field is genuinely `Optional` — there is no "unknown" sentinel anywhere. |
| `src/gramsaathi/data/loaders.py` | `load_mimic_ed()`, `load_ktas()`, `load_colour_mapping()`, `summarise()`. |
| `src/gramsaathi/data/splits.py` | Patient-grouped splits + `assert_no_patient_leak()`. |
| `src/gramsaathi/data/prompts.py` | `build_patient_prompt(record, use_vitals)` and the knowledge-prompt slot Phase 3 fills. |
| `src/gramsaathi/data/io.py` | Lossless parquet round trip. |
| `scripts/build_dataset.py` | Load → split → write parquet → print aggregates. Safe to run on credentialed data. |
| `configs/colour_mapping.yaml` | CR-001 (ESI) and CR-002 (KTAS), both draft. |
| `docs/data_card.md` | Sources, handling rules, field notes, and seven honest limitations. |

Tests: **57 passed, 0 skipped**, lint clean.

---

## The five decisions worth understanding

### 1. Prompts omit, they never fill in

Hard Rule 7 says missing fields are omitted, never imputed. The test that enforces it
checks the built prompt contains none of `None`, `nan`, `unknown`, `N/A` or `missing`.
If a patient has no thermometer reading, the prompt has no temperature line — it does
not say "temperature: unknown", because that sentence is itself information the model
would learn from.

### 2. The RQ1 ablation is provably clean

`test_with_and_without_vitals_differ_only_by_the_vitals_line` takes one record, builds
both prompts, and asserts the difference is **exactly one line** and that line starts
with `Vital signs:`. This matters for your paper: if the two arms differed anywhere
else, any accuracy gap could not be attributed to vitals, and RQ1 would be unanswerable.

There is a companion test for the village case: when no vitals were recorded, both arms
produce *identical* strings — the ablation becomes a no-op, which is exactly the
situation that motivates the whole project.

### 3. Splits hash the patient rather than shuffling them

Each `patient_id` is hashed to a number in [0, 1) and that line is cut at 0.70 / 0.85.
Two reasons this beats a seeded shuffle:

- **It is stable as data grows.** When full MIMIC arrives, a patient already in the
  test set stays there. With a shuffle, adding 400k patients reshuffles everyone, and
  every result you reported before becomes incomparable to every result after.
- **It does not depend on row order** coming off disk.

The cost: with only 60 patients the realised split can be visibly off 70/15/15. Read
the printed counts, not the nominal fractions. (decisions.md D-005)

`assert_no_patient_leak()` runs inside `build_dataset.py` on **every run**, not only in
tests, so a leak cannot reach disk even if someone edits the splitter later.

### 4. Two places we refused to guess

- **KTAS sex.** The Kaggle download does not document whether 1 is female or male. If
  we guessed wrong, the error would be silent, systematic, and would corrupt any
  sex-conditional rule — including pregnancy rules in Phase 3. So `load_ktas` records
  `sex=None` by default; `trust_sex_encoding=True` is there for when you confirm it.
  (D-006)
- **Implausible vitals.** A heart rate of 900 is dropped, not clipped to 250 and not
  replaced by a median. Clipping invents a number that then *looks* measured. (D-007)

### 5. GREY has no rank

`rank(Colour.GREY)` raises instead of returning a number. GREY means "abstained", which
is a different kind of answer from a severity, not a point on the scale. If we gave it
rank 0, Hard Rule 2's `final = max(core, agent)` clamp could silently turn a RED into a
GREY. Raising forces every call site to handle abstention on purpose. (D-008)

---

## Dataset quirks now handled in code

- **MIMIC has no age** — it lives in MIMIC-IV's `patients` table, which the ED module
  does not ship. Every MIMIC record has `age_years=None`. *This has a real consequence
  for Phase 3:* age-conditional danger-sign rules can never fire on MIMIC data.
- **MIMIC temperature is Fahrenheit** and is converted. `build_dataset.py` prints the
  median temperature so you can verify at a glance — it should read ~37 °C. On the
  synthetic pipeline check it printed exactly 37.0.
- **MIMIC `pain` is free text** (`denies`) → missing, not 0.
- **MIMIC blank `acuity`** → unlabelled, excluded downstream, never filled in.
- **KTAS is `sep=";"`, `encoding="cp1254"`.** A test proves the pandas defaults
  genuinely fail on it rather than just asserting we passed the right arguments.
- **KTAS has no person id** — each row is its own patient, the direction that cannot
  cause a leak.

---

## How to run it

```bash
make test
uv run python scripts/build_dataset.py            # once data is on disk
uv run python scripts/build_dataset.py --help
```

Right now it exits with a message telling you to download the demo, because there is
no data. Verified end to end against a synthetic MIMIC-shaped fixture: 116 records /
60 patients loaded, split 77/15/24 with no leak, three parquet files written, median
temperature 37.0 °C. That fixture was throwaway — it is not in the repo and no metric
was computed from it.

---

## What is still a placeholder or draft

- **No real data.** Demo: <https://physionet.org/content/mimic-iv-ed-demo/2.2/> → ZIP
  in project root → `make data-demo`. KTAS → `data/raw/ktas/data.csv`.
- **CR-001 / CR-002 colour mappings are draft**, and they are the most consequential
  clinical assumption in the project — every label and every metric depends on them.
  Three priority questions are written up at the top of `docs/CLINICAL_REVIEW.md`.
- **KTAS sex and arrival-mode encodings** are `source: TODO`.
- **No temporal split** until full MIMIC arrives (D-004).
- **`pregnant` is never populated** by either loader — neither dataset records it. It
  will come from the ASHA intake form in Phase 5, which matters because pregnancy
  danger signs are one of the four Phase 3 rule groups.

---

## Next

Phase 2 — the evaluation harness: safety metrics (`missed_red_rate` first), TF-IDF and
majority-class baselines in both vitals settings, the MLflow-backed experiment runner,
and reading the KUTS repository to write `docs/kuts_notes.md`.

Worth knowing before you start: Phase 2 wants baselines run on data, so downloading the
demo now would let it produce a real (if meaningless) results table rather than a
skipped one.


---

## Addendum — what the real demo data changed

The MIMIC-IV-ED demo arrived after the phase was first written. It was moved to the
documented location `data/raw/mimic-iv-ed-demo-2.2/` and all seven files verified
against the published SHA-256 checksums. Loading it found one real bug and two facts
that constrain Phase 2.

### The bug: temperature units are mixed

Phase 1 converted `triage.temperature` from Fahrenheit, following MIMIC's own
documentation. The real column minimum turned out to be **36.5** — a Celsius reading
among 195 Fahrenheit ones. The blanket conversion turned it into 2.5 °C, and the
plausibility filter then discarded it as impossible.

One lost row on the demo is nothing. The shape of the failure is not: it is silent and
**biased**. A Celsius-recorded fever of 38.9 converts to 3.8 and disappears, so blanket
conversion preferentially deletes the febrile patients the danger-sign rules exist to
catch. On full MIMIC (~425k stays) that could be thousands of records with nothing in
the output to indicate a problem.

Fixed by deciding the unit per value: below 50 is Celsius, at or above 50 is Fahrenheit.
That is unambiguous because the plausible Celsius (25–45) and Fahrenheit (77–113) ranges
do not overlap. (D-010)

**The wider lesson:** the plausibility filter *masked* this bug by quietly removing its
evidence. Any filter that discards values needs someone looking at what it discarded —
which is why the build script now prints per-vital coverage counts.

### Fact 1: the demo's label distribution is severely skewed

| ESI acuity | n | colour |
|---|---|---|
| 1 | 18 | RED |
| 2 | 97 | RED |
| 3 | 90 | YELLOW |
| 4 | 2 | GREEN |
| 5 | **0** | GREEN |
| missing | 15 | unlabelled |

52% RED, against roughly 25% in full MIMIC-IV-ED. The MIMIC-IV demo selects 100 patients
who were hospital *inpatients*, so their ED encounters are systematically sicker than a
real ED case mix.

**GREEN has two examples in the entire dataset, both in train.** Val and test contain
zero. Per-class recall and precision for GREEN are undefined there, and any
macro-averaged metric on the demo is meaningless — a stronger statement than the usual
"~100 patients, pipeline check only".

### Fact 2: 15 records have no label

They are written to parquet with `colour = None` and **must be filtered** before
training or metrics. Phase 2 has to do this explicitly.

Both facts are now printed as warnings by `build_dataset.py` on every run, so they
cannot be forgotten.

### Measured output

```
records: 222   patients: 64
by colour: {'GREEN': 2, 'RED': 115, 'UNLABELLED': 15, 'YELLOW': 90}
train  130 records / 41 patients      val  37 / 8      test  55 / 15
median temperature 36.7 C   (unit handling correct)
vitals coverage 82-90% per field
```

No patient leak. Three parquet files in `data/processed/`.
