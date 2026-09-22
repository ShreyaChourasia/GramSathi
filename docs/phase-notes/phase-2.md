# Phase 2 — Evaluation harness and baselines

**Date:** 2026-09-22 · **Status:** complete

---

## What this phase was for

Build a trustworthy way to measure any model, plus simple baselines — **before** the
fancy model exists, so it has something honest to beat rather than a target invented
after the fact.

---

## What was built

| File | What it does |
|---|---|
| `src/gramsaathi/eval/metrics.py` | Safety metrics first, then the usual classification metrics, calibration and the coverage–accuracy curve. |
| `tests/test_metrics.py` | 28 tests, each with the arithmetic worked out in its docstring. |
| `src/gramsaathi/eval/baselines.py` | Majority class and TF-IDF + logistic regression, both reading the same prompt the real model will. |
| `src/gramsaathi/eval/runner.py` | Config-driven runs, MLflow tracking, git-commit provenance, test-split guard. |
| `configs/experiments/phase2_baselines.yaml` | The four runs: two models × with/without vitals. |
| `scripts/report.py` | Writes `results/<experiment>.md` and `.json`. |
| `docs/kuts_notes.md` | What we learned from reading the KUTS reference implementation. |

`make baselines` runs the whole thing. Tests: **111 passed**, lint clean.

---

## The result, and what it teaches

```
| Run                  | Vitals | Missed RED ↓ | Over-referral ↓ | Macro F1 ↑ | QWK ↑  | Acc ↑ |
|----------------------|--------|--------------|-----------------|------------|--------|-------|
| majority_no_vitals   | no     | 0.000        | 0.444           | 0.357      | 0.000  | 0.556 |
| majority_with_vitals | yes    | 0.000        | 0.444           | 0.357      | 0.000  | 0.556 |
| tfidf_no_vitals      | no     | 0.250        | 0.361           | 0.438      | -0.066 | 0.500 |
| tfidf_with_vitals    | yes    | 0.300        | 0.222           | 0.600      | 0.203  | 0.611 |
```

**PIPELINE CHECK ONLY.** 64 patients, zero GREEN in val. Do not read a finding into any
of these numbers. But two things in the *shape* of the table are real lessons.

### The majority baseline scores perfectly on safety and is useless

It has `missed_red_rate` **0.000** and RED sensitivity **1.000** — apparently flawless.
It achieves this by predicting RED for every single patient, which on this RED-heavy
demo is the majority class. It also sends 44% of patients who did not need it to
hospital.

This is exactly why the report table always carries `over_referral_rate` next to
`missed_red_rate`. A single safety number is trivially gamed by a worthless model; the
pair is not. If we ever publish a missed-RED figure without its counterweight, this
table is the reason someone will be right to distrust it. (decisions.md D-013)

It is also why the majority baseline earns its place rather than being deleted as
trivial — it is the concrete demonstration of the trap.

### TF-IDF gets a *worse* missed-RED with vitals than without

0.250 → 0.300. On 36 validation records from 8 patients, that difference is one or two
cases and means nothing statistically. Recorded here only so it is not quietly
forgotten, and because it is a useful reminder that the with-vitals arm is not
automatically the better one.

---

## The three things worth understanding

### 1. Abstention could hide danger, so it is reported three ways

Predictions may be GREY — the system declining to answer, sending the case to a human.
Standard selective prediction excludes those cases from accuracy metrics and reports
coverage alongside.

But that convention can hide the thing we most need to see. If the system abstains on
every hard RED, its `missed_red_rate` looks superb. So:

- `missed_red_rate` — computed on covered cases (GREY excluded)
- `red_abstention_rate` — how many true REDs it abstained on, always reported
- `red_sent_home_rate` — true REDs predicted **GREEN**, the catastrophic error, named
  separately because a RED called YELLOW still reaches a doctor while a RED called GREEN
  is told to stay home
- `coverage` — so "abstain on everything" is visible instantly

**Whether a GREY on a true RED should count as a missed RED is a clinical question, and
we have not answered it.** It is logged as **CR-003** in `docs/CLINICAL_REVIEW.md` with
the argument on both sides. Until a clinician rules, both numbers are reported and
neither is buried.

### 2. Every metric has a hand-computed test

Not "matches sklearn" — a metric confirmed only against another library just agrees with
someone else's edge-case choices, which is precisely where implementations differ. Each
test states its arithmetic in the docstring so the expected number can be verified by
reading. The QWK test works the full 3×3 matrix by hand and *then* cross-checks against
sklearn as independent confirmation.

Some deliberate edge-case choices, each tested:
- No RED cases in a split → sensitivity is **NaN**, not 1.0. "Perfect safety" on evidence
  that does not exist is the most dangerous possible default.
- A class absent from the split is **skipped** in macro-F1, not scored 0 — GREEN has no
  val examples, and scoring it 0 would drag the mean down for a reason unrelated to the
  model.

### 3. The test split is behind a flag

`run_experiment` refuses `eval_split: test` unless explicitly given `allow_test=True`,
and a test asserts the shipped config points at `val`.

Hard Rule 8 says the GREY threshold is calibrated on validation, never test. That rule
rarely breaks by decision — it breaks by glancing at test numbers while tuning, a few
times, until something works, after which test has silently become validation and the
reported generalisation is fiction. The flag makes each look a deliberate act.
(decisions.md D-012)

Provenance travels with every result: seed, git commit, timestamp, training size. The
commit hash gets a `-dirty` suffix when the tree has uncommitted changes, so a result can
never quietly claim a code state it did not have.

---

## Reading KUTS — five findings

Full notes in `docs/kuts_notes.md`. We read the **code** (800 lines, cloned to the
gitignored `third_party/KUTS`); we have **not** read the paper, and the notes are
explicit about which claims come from which.

1. **KUTS is text-only.** Its `forward()` takes thirteen arguments including every vital
   sign — and ignores all of them, using only the text encoder output. Vitals reach the
   model purely as words in the prompt. *This validates our whole approach:* our
   prompt-based design is what the reference method actually does, not a simplification
   of it.
2. **The knowledge-prompt builder is missing from the repo.** `know_text` is read from a
   pickle; `classify_medical_conditions(temp, hr, breath, sp, spo)` appears only as a
   commented-out call and is defined nowhere. The paper's central contribution is not
   reproducible from this code. We cannot diff our danger-sign sentences against theirs —
   but equally, there is no canonical wording we must match.
3. **The uncertainty head is evidential (Dirichlet)** — worth borrowing in Phase 4, and
   reading it first will save time there. Two things not to copy: `sigmoid` on
   multi-class logits, and no calibration against held-out data.
4. **The split is class-stratified but not patient-grouped.** MIMIC patients have
   multiple stays (3.5 each in our demo), so the same person can appear in train and
   test. *We must not inherit this.* When our numbers are compared to theirs, our
   patient-grouped split may make us look worse while being sounder — and the write-up
   has to say so rather than quietly benefit from the confusion.
5. **`torch.manual_seed(0)` is commented out.** The split is unseeded, so the published
   numbers cannot be regenerated and variance is unknown.

No licence file ships with the repository, so we read it for understanding and vendor
nothing. `third_party/` is gitignored.

---

## How to run it

```bash
make baselines        # build dataset + run the four baseline runs + write results/
uv run python scripts/report.py configs/experiments/phase2_baselines.yaml
```

Results land in `results/phase2_baselines.{md,json}`. MLflow tracking goes to a local
SQLite file under `mlruns/` (gitignored) — nothing leaves the machine, which matters
because runs on credentialed data will log there too.

---

## What is still a placeholder or draft

- **CR-003 is unanswered** — the abstention accounting question above. It changes the
  headline safety number in the paper.
- **No KTAS data.** It remains the single most useful thing to add: 1,267 rows with a
  realistic spread would give val and test actual GREEN examples, which the demo cannot.
- **No real conclusions are possible yet** and none are claimed. Every table carries the
  pipeline-check label automatically, attached by `data_note_for()` rather than by
  someone remembering to write it.
- **Baselines are text-only** by design (D-011). A stronger numeric-vitals baseline needs
  clinical binning thresholds, which is Phase 3/4 territory.
- **The coverage–accuracy curve is implemented and tested but not yet plotted** — there
  is no model with meaningful uncertainty to plot it for until Phase 4.

---

## Next

Phase 3 — the core research contribution: symptom lexicon, the transparent concept
matcher, medspaCy ConText assertion with **backward** Hindi negation triggers,
danger-sign rules, and the escalate-only override. It is the first phase where clinical
content is written in bulk, so `docs/CLINICAL_REVIEW.md` will grow substantially.

Worth doing before it: get a clinical co-investigator confirmed. Phase 3 can be *built*
without one, but it cannot be *finished* without one, and the review backlog is about to
get much larger than three items.
