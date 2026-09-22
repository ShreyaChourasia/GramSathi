# Data Card

What data GramSaathi uses, where it comes from, what it contains and — most
importantly — what it cannot tell us. **Aggregates only.** No row-level content
appears here or in any script output.

Last updated: 2026-09-22 (Phase 1, after loading the real demo).

---

## Sources

| Dataset | Access | On disk? | Label | n |
|---|---|---|---|---|
| MIMIC-IV-ED **demo** 2.2 | Open access | **yes**, checksums verified | `triage.acuity` (ESI 1–5) | **222 stays / 64 patients** |
| MIMIC-IV-ED **full** | Credentialed (PhysioNet DUA) | application pending | ESI 1–5 | ~425k stays |
| MIMIC-IV-Ext CDS | Credentialed (PhysioNet DUA) | not obtained | — | — |
| KTAS (Kaggle) | Open | **not yet downloaded** | `KTAS_expert` (KTAS 1–5) | 1,267 rows |
| Negation stress set | Ours, hand-written | Phase 3 | expected assertion per concept | ~60 |
| Clinical vignettes | Ours, clinician-written | Phase 9 | expected colour | TBD |

The MIMIC demo is on disk at `data/raw/mimic-iv-ed-demo-2.2/`; all seven files pass
their published SHA-256 checksums. Numbers below marked **measured** come from
`scripts/build_dataset.py`. KTAS is not yet downloaded.

### Measured: MIMIC-IV-ED demo

222 ED stays, 64 patients (3.5 stays per patient — which is why splits group on person).

| Raw ESI acuity | n | → colour |
|---|---|---|
| 1 | 18 | RED |
| 2 | 97 | RED |
| 3 | 90 | YELLOW |
| 4 | 2 | GREEN |
| 5 | **0** | GREEN |
| missing | 15 | unlabelled |

**This distribution is severely skewed and is not representative of an emergency
department.** 52% RED against roughly 25% in full MIMIC-IV-ED; GREEN is essentially
absent. The MIMIC-IV demo selects 100 patients who were hospital inpatients, so the ED
encounters attached to them are systematically sicker than a real ED case mix.

Consequences that matter downstream:

- **GREEN has 2 examples in the entire dataset**, both in the train split. The val and
  test splits contain **zero** GREEN, so per-class recall and precision for GREEN are
  undefined there, and any macro-averaged metric computed on the demo is meaningless.
  `build_dataset.py` prints this as a warning on every run.
- **15 records have no `acuity`** and load unlabelled. They are written to parquet with
  `colour = None` and must be filtered before training or metrics.
- Class weighting, calibration and the GREY threshold cannot be tuned on this data at
  all — there is nothing to tune them against.

Vital-sign coverage (measured, % of 222 records): temperature 88%, heart rate 89%,
respiratory rate 90%, SpO2 89%, systolic BP 90%, diastolic BP 89%, pain 82%. Median
temperature 36.7 °C — the quick check that unit handling is correct.

---

## Handling rules

### Credentialed data — MIMIC-IV-ED full, MIMIC-IV-Ext CDS

Under the PhysioNet data use agreement these must be processed **locally only**.
No assistant reads, prints or greps them; `.claude/settings.json` denies reads of
those directories. The workflow is: we write the code, Priyam runs it, and only
**aggregate output** (counts, medians, metric tables) is shared back.
`scripts/build_dataset.py` and `loaders.summarise()` are built to print aggregates
only, so they are safe to run on the full dataset and paste the output.

### Open data — MIMIC demo, KTAS

Free to inspect. **The demo has ~100 patients: no result computed on it means
anything.** Every such result is labelled *pipeline check only*.

---

## Field-level notes

### MIMIC-IV-ED

- **No age.** The ED module has no age column; age lives in MIMIC-IV's `patients`
  table (`anchor_age`), which the ED dataset does not ship. Every MIMIC record has
  `age_years = None`. *Consequence:* age-conditional danger-sign rules (Phase 3) can
  never fire on MIMIC data, which limits what MIMIC can validate about them.
- **Temperature is recorded in MIXED units.** MIMIC documents `triage.temperature` as
  Fahrenheit, and it mostly is (195 of 196 demo values, range 95.6–100.3 °F) — but the
  demo also contains one value of **36.5, which is Celsius**. Converting the whole
  column blindly turns that into 2.5 °C, which then looks implausible and is silently
  discarded. So a blanket conversion quietly deletes the Celsius-recorded rows,
  including any febrile ones. `_normalise_temperature()` therefore decides per value,
  which is unambiguous because the plausible Celsius (25–45) and Fahrenheit (77–113)
  ranges do not overlap. See decisions.md D-010.
  Sanity check from the build output: median temperature should sit near **37 °C**.
- **`pain` is free text and out of range.** The demo contains `unable`, `UA`,
  `Critical`, `uta`, `ett`, `o` (12 non-numeric values), plus **seven values of 13 on a
  0–10 scale**. All become missing, never 0.
- **`acuity` can be blank** — 15 of 222 in the demo. Such records load as unlabelled
  (`colour = None`) and must be excluded from training and metrics, not filled in.
- **Other out-of-range values exist**: diastolic BP reaches 879 in the demo. Dropped.
- Multiple ED stays per patient are common — this is exactly why splits group on
  `subject_id`.

### KTAS

- **Semicolon-separated, cp1254-encoded** (Turkish Windows codepage). The pandas
  defaults raise outright on it; `tests/test_loaders.py` pins this behaviour.
- **Vitals contain "could not measure"-style text**, coerced to missing.
- **Sex encoding is undocumented** in the Kaggle download. `load_ktas` records
  `sex = None` by default rather than risk a systematically inverted field. Set
  `trust_sex_encoding=True` only once confirmed against the dataset's paper.
  `source: TODO`.
- **Arrival-mode encoding is also unconfirmed** — `source: TODO`.
- **No person identifier.** Each row is treated as its own patient. This is the
  conservative direction: it cannot leak a patient across splits, it can only fail to
  group two encounters that were really the same person.

---

## Labels

Both scales are mapped to colours by `configs/colour_mapping.yaml` (CR-001, CR-002),
**draft, pending clinician sign-off**:

| Scale level | Colour |
|---|---|
| 1, 2 | RED |
| 3 | YELLOW |
| 4, 5 | GREEN |

GREY is never a dataset label. It is produced by the abstention mechanism in Phase 4,
and `PatientRecord` rejects it as a label value.

---

## Splits

Patient-grouped, 70/15/15, seed 42, assigned by hashing `patient_id`. No patient
appears in two splits — enforced by `assert_no_patient_leak()`, which runs on every
build, not only in tests.

Two consequences of hashing rather than shuffling:

- **Stable as data grows.** When full MIMIC arrives, patients already assigned keep
  their split, so earlier evaluations stay comparable.
- **Fractions are approximate on small data.** With only 60 patients the realised
  split can be noticeably off 70/15/15; it converges as n grows. Read the printed
  per-split counts rather than assuming the nominal fractions.

A **temporal split** is added once full MIMIC arrives (decisions.md D-004).

---

## Known limitations

These are the honest caveats that belong in the paper's limitations section.

1. **Source mismatch is the central threat to validity.** MIMIC is a US emergency
   department; KTAS is a Korean one. GramSaathi is for an ASHA worker in an Indian
   village. Case mix, language, presentation and available resources all differ.
   Performance on these datasets is evidence that the *method* works, not evidence
   that the *system* works in the field.
2. **The text is clinician-written, not patient-spoken.** Chief complaints are terse
   professional shorthand ("SOB", "CP"). Our actual input is a family member speaking
   Hindi or Hinglish. Phase 3's evaluation sets exist because these datasets cannot
   test that gap at all.
3. **No Hindi or Hinglish anywhere in the training data.** Multilingual behaviour
   rests entirely on the encoder's pretraining plus our hand-built eval sets.
4. **Labels encode resource use in a well-resourced ED**, which is not the same
   construct as "needs referral from a village". See CR-001 open questions.
5. **Vitals are near-complete in both datasets and near-absent in our setting.**
   That inversion is precisely what RQ1 measures — but it also means the
   "without vitals" arm is an artificial ablation of a rich dataset, not a sample of
   genuinely vitals-free encounters.
6. **No outcome data.** Both labels are a triage assignment made by a human, not a
   verified outcome. We are learning to imitate triage decisions, including their
   errors, not to predict what actually happened to the patient.
7. **Demo results are meaningless.** ~100 patients. Pipeline check only.
