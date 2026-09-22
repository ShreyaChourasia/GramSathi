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
| _(none yet — populated from Phase 1 onward)_ | | | | | | |

---

## Reviewer notes

_(free text — record disagreements, requested changes and rationale here)_
