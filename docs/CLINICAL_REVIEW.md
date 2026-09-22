# Clinical Review Register

Every clinical item in GramSaathi — every rule, mapping, threshold and question —
is **draft** until the clinical co-investigator signs it off. This file is the single
place they review them all.

**Clinical co-investigator:** _not yet confirmed_
**Last reviewed:** _never_

Neither Priyam nor Claude is a doctor. Nothing here is validated. The system is a
screening and referral aid: it never diagnoses and never advises treatment.

---

## How to review

For each row: read the item in its config file, then set **Status** to one of
`approved`, `approved_with_changes` or `rejected`, and add your initials and the date.
Anything marked `source: TODO` is a detail we could not verify and are explicitly
asking you to supply.

Status values used in the YAML files:

| Value | Meaning |
|---|---|
| `draft_needs_clinician_signoff` | Written by us, not yet reviewed. **Default for everything.** |
| `approved` | Reviewed and accepted as written. |
| `approved_with_changes` | Accepted after edits recorded in this file. |
| `rejected` | Must not be used. |

---

## Items awaiting review

| ID | Item | Config file | Source | Status | Reviewer | Date |
|---|---|---|---|---|---|---|
| CR-001 | ESI 1–5 → colour (1–2 RED, 3 YELLOW, 4–5 GREEN) | `configs/colour_mapping.yaml` | `source: TODO` — provisional, from our build plan | `draft_needs_clinician_signoff` | — | — |
| CR-002 | KTAS 1–5 → colour (same shape as CR-001) | `configs/colour_mapping.yaml` | `source: TODO` — assumes KTAS N ≡ ESI N | `draft_needs_clinician_signoff` | — | — |

---

## Priority questions for the first review

These two rows are the highest-stakes clinical assumptions in the project so far —
every training label and every reported metric depends on them.

1. **CR-001, ESI 3 → YELLOW.** ESI 3 is a wide band containing both genuinely unwell
   and fairly well patients. Does mapping all of it to YELLOW under-refer the sick
   tail? Is there a sub-group that should be RED?
2. **CR-001, transportability.** ESI encodes *expected resource use in a
   well-resourced US emergency department*. A village has different resources, so the
   same clinical state may warrant a different action. Does that weaken ESI as a
   training label for our setting, and if so how should we account for it?
3. **CR-002, scale equivalence.** We assume KTAS level N is clinically equivalent to
   ESI level N. If that is wrong, pooling the two datasets injects systematic label
   noise. Is the assumption defensible?

---

## Reviewer notes

_(free text — record disagreements, requested changes and rationale here)_

---

## CR-003 — Does an abstention (GREY) on a true RED count as a missed RED?

**Raised:** Phase 2, 2026-09-22 · **Status:** `draft_needs_clinician_signoff`

This is a measurement question with a clinical answer, and it changes the headline
safety number in the paper, so we are not deciding it ourselves.

When the system answers GREY it abstains, and the case goes to a teleconsult with a CHO
or doctor. If that patient was in fact RED:

- **Argument that it is not a miss:** a human clinician now sees the case, which is a
  real safety net. Counting it as a miss would penalise the system for correctly
  recognising its own uncertainty, and would push us toward a model that guesses.
- **Argument that it is a miss:** the RED action is "call 108 **now**". A teleconsult
  is slower, depends on connectivity and on someone answering, and in a village at
  night may not happen at all. For a genuine emergency that delay can be the outcome.

**What the code does meanwhile:** `missed_red_rate` is computed on covered cases only
(GREY excluded), and `red_abstention_rate` is reported next to it always, so neither
number can hide the other. Nothing is buried either way.

**What we need from you:** which convention should the paper's headline
`missed_red_rate` use? A third option is available — count a GREY on a true RED at some
partial weight — but we would rather you chose one of the two clean definitions than
invent a weighting.

| ID | Item | Config file | Source | Status | Reviewer | Date |
|---|---|---|---|---|---|---|
| CR-003 | Abstention accounting in the safety metric | `src/gramsaathi/eval/metrics.py` | `source: TODO` — measurement convention, needs a clinical judgement | `draft_needs_clinician_signoff` | — | — |
