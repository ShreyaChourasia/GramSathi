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
