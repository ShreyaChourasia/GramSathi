# Evaluation sets

Hand-built data we own, committed to the repository (unlike everything in `data/`).

---

## `negation_stress.csv` — 66 items

Tests whether the assertion layer correctly decides that a detected symptom is
present, denied, hypothetical, historical, or someone else's. Covers Hinglish (43),
Devanagari Hindi (13) and English (10).

### ⚠️ Provenance — read this before quoting any number from it

**These items were drafted by the AI assistant, not by a native speaker or a
clinician.** CLAUDE.md says never to put synthetic or LLM-generated text into a test
set, and this sits uncomfortably close to that line. It is committed anyway because
the build plan calls for it and because the alternative — no negation testing at all
until a native speaker is available — is worse. But the limitation is real and has to
travel with the numbers:

1. **Circularity.** The same assistant wrote the lexicon *and* these test items, so
   the set can only contain phrasings that were already thought of. It measures
   internal consistency, not coverage of how people actually speak. A phrasing nobody
   anticipated is invisible to both the lexicon and the test.
2. **Not validated Hinglish.** Spellings and constructions are plausible but
   unreviewed. Real ASHA-recorded speech will differ, probably a lot.
3. **Not a clinical instrument.** It tests linguistic behaviour only. Nothing here
   says a rule is clinically correct.

**What it is good for:** catching regressions. If a change to the rules breaks
backward negation, this set will say so immediately, and that is worth having.

**What it is not good for:** any claim about real-world accuracy. Do not put a number
from this set in a paper as an accuracy result without saying who wrote the items.

### Before it becomes a real evaluation set

- [ ] A native Hindi/Hinglish speaker reviews every item for naturalness and fixes
      the spellings.
- [ ] Items are added that were **not** derived from the lexicon — ideally
      transcribed from real ASHA conversations, which is the only way to break the
      circularity.
- [ ] A second annotator labels independently and inter-annotator agreement is
      reported.

### Columns

| Column | Meaning |
|---|---|
| `id` | Stable identifier |
| `language` | `hi_latn` (Hinglish), `hi` (Devanagari), `en` |
| `text` | The utterance |
| `patient_relation` | Who the patient is, relative to the speaker — drives experiencer logic |
| `patient_age` | Age in years, for age-conditional rules |
| `concept_id` | Which concept this row is asserting about |
| `expected_assertion` | `ASSERTED`, `NEGATED`, `HYPOTHETICAL`, `HISTORICAL`, `OTHER_PERSON`, or `NOT_DETECTED` |
| `note` | Why the item exists |

`NOT_DETECTED` means no concept should be found at all — it guards against a matcher
that fires on the absence of a symptom.

---

## `vignettes/` — Phase 9

Clinician-written case vignettes with expected colours, two independent reviewers and
Cohen's kappa between them. **Not yet created.** These, unlike the file above, must be
written by clinicians — they are the actual clinical evaluation.
