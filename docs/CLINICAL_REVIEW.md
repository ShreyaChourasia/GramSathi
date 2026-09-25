# Clinical Review Register

Every clinical item in GramSaathi — every rule, mapping, threshold and question —
is **draft** until the clinical co-investigator signs it off. This file is the single
place they review them all.

**Clinical co-investigator:** _not yet confirmed_
**Last reviewed:** _never_

Neither Shreya nor Claude is a doctor. Nothing here is validated. The system is a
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

---

## Phase 3 items — danger-sign rules and clinical NLP

**This is the bulk of the clinical content in the project.** 20 danger-sign rules plus
the lexicon and assertion rules that feed them. None has been reviewed.

### How a rule behaves

A rule fires only on **ASSERTED** symptoms — a denied, hypothetical, historical or
someone-else's symptom can never trigger one. A matched rule can only **raise** the
triage level, never lower it. Its `knowledge_sentence` is inserted into the model's
input, so its wording matters as much as its logic.

### Priority questions for Phase 3

1. **Rules with no severity qualifier over-refer.** DS-024 (any bleeding), DS-025 (any
   breathlessness) and DS-034 (any fever) fire on a bare mention. A paper cut and a
   haemorrhage are the same to DS-024. Should these stay as written, or wait until we
   can detect severity in speech?
2. **Two rules we invented rather than lifted from a guideline.** DS-005 (child fever +
   cannot drink) and DS-033 (diarrhoea + cannot drink) are combinations we constructed.
   They are the most likely to be wrong.
3. **DS-032 mentions cooling**, which edges toward treatment advice and may breach Hard
   Rule 10. Rewrite or remove?
4. **DS-013 is YELLOW, not RED** (reduced fetal movement). That level is a clinical
   judgement we are not qualified to make.
5. **No rule uses sex.** Is that a gap?
6. **Age cut-offs**: IMNCI rules are written as "5 years or under". Where age is
   *unknown* the rule deliberately does **not** fire, because firing would mean
   guessing the age. On MIMIC data, age is always unknown — so none of the child rules
   can ever fire there.

### Items

| ID | Item | Config file | Source | Status | Reviewer | Date |
|---|---|---|---|---|---|---|
| CR-100 | Symptom lexicon: 19 phrase concepts + 4 composite concepts, 3 languages | `configs/symptom_lexicon.yaml` | surface forms are linguistic; concept set is clinical | `draft` | — | — |
| CR-101 | Assertion rules: negation / hypothetical / historical triggers, family terms | `configs/assertion_rules.yaml` | linguistic, but a wrong trigger deletes a symptom | `draft` | — | — |
| DS-001 | Child unable to drink or breastfeed | `configs/danger_signs.yaml` | IMNCI general danger signs. Wording and age cut-off to be confirmed against the  | `draft` | — | — |
| DS-002 | Child vomiting everything | `configs/danger_signs.yaml` | IMNCI general danger signs. Wording to be confirmed. | `draft` | — | — |
| DS-003 | Child with convulsions | `configs/danger_signs.yaml` | IMNCI general danger signs. Wording to be confirmed. | `draft` | — | — |
| DS-004 | Child lethargic or unconscious | `configs/danger_signs.yaml` | IMNCI general danger signs. Wording to be confirmed. | `draft` | — | — |
| DS-005 | Child with fever and inability to drink | `configs/danger_signs.yaml` | `source: TODO` — combination rule, not taken from a specific guideline. Clinician to co | `draft` | — | — |
| DS-010 | Bleeding in pregnancy | `configs/danger_signs.yaml` | `source: TODO` — commonly listed as a pregnancy danger sign; specific guideline referen | `draft` | — | — |
| DS-011 | Convulsions in pregnancy | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-012 | Severe headache with visual disturbance in pregnancy | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-013 | Reduced fetal movement | `configs/danger_signs.yaml` | `source: TODO` — level (YELLOW vs RED) is a clinical judgement we are not qualified to  | `draft` | — | — |
| DS-020 | Chest discomfort with breathlessness in an adult | `configs/danger_signs.yaml` | `source: TODO` — widely used red-flag combination; specific guideline reference needed. | `draft` | — | — |
| DS-021 | Chest discomfort alone in an adult | `configs/danger_signs.yaml` | `source: TODO` — level is a clinical judgement; deliberately lower than DS-020. | `draft` | — | — |
| DS-022 | Unconsciousness at any age | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-023 | Convulsions at any age | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-024 | Active bleeding | `configs/danger_signs.yaml` | `source: TODO` — severity of bleeding is not modelled; this may over-trigger. Clinician | `draft` | — | — |
| DS-025 | Severe breathlessness | `configs/danger_signs.yaml` | `source: TODO` — no severity qualifier is modelled, so mild breathlessness triggers thi | `draft` | — | — |
| DS-030 | Snakebite | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-031 | Poisoning or harmful ingestion | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-032 | Heat exposure with altered consciousness | `configs/danger_signs.yaml` | `source: TODO` — 'immediate cooling' may count as treatment advice; check against Hard  | `draft` | — | — |
| DS-033 | Diarrhoea with inability to drink | `configs/danger_signs.yaml` | `source: TODO` — specific guideline reference needed. | `draft` | — | — |
| DS-034 | Prolonged fever | `configs/danger_signs.yaml` | `source: TODO` — duration is not modelled, so this fires on any reported fever. Clinici | `draft` | — | — |

---

## CR-004 — The under-triage to over-triage cost ratio

**Raised:** Phase 4, 2026-09-24 · **Status:** `draft_needs_clinician_signoff`
**Config:** `configs/model.yaml`, `under_triage_cost: 4.0` / `over_triage_cost: 1.0`

The training loss penalises mistakes asymmetrically. Under-triage — telling a sick
patient to stay home — is currently treated as **four times** worse than over-triage,
and the penalty also scales with the size of the gap:

| Truth | Predicted | Cost |
|---|---|---|
| RED | GREEN | **8** |
| RED | YELLOW | 4 |
| YELLOW | GREEN | 4 |
| GREEN | YELLOW | 1 |
| GREEN | RED | 2 |
| anything | itself | 0 |

**4:1 is a starting point we chose, not a validated value.** It is the single knob that
trades missed REDs against unnecessary referrals, and both sides have a real cost: a
missed RED can kill someone; an unnecessary referral costs a family a day's wages and a
bus fare, burns the ASHA worker's credibility, and consumes PHC capacity that another
patient needed.

**What we need from you:** is 4:1 about right for this setting, or should it be 2:1,
10:1, or something else? There is no purely technical answer — it depends on how costly
a wasted trip actually is for these families and how stretched the local PHC is.

Related: **CR-003** (does a GREY on a true RED count as a missed RED?) shapes the same
trade from the measurement side.

| ID | Item | Config file | Source | Status | Reviewer | Date |
|---|---|---|---|---|---|---|
| CR-004 | Under-triage : over-triage cost ratio (4:1) | `configs/model.yaml` | `source: TODO` — our choice; needs clinical and operational judgement | `draft_needs_clinician_signoff` | — | — |

---

## Phase 5 items — agents, questions, safeguarding, facilities

### CR-005 — The self-harm trigger list and crisis response

**Config:** `configs/safeguarding.yaml` · **Status:** `draft_needs_clinician_signoff`

This is the one path that produces **no triage colour at all**. A person in crisis is
not a triage category, and returning RED would push an ASHA worker toward an ambulance
when what is needed is a human staying with them. It is deterministic and runs before
everything else, so no downstream failure can skip it.

**The list is deliberately broad** — a false positive costs a conversation, a missed one
can cost a life. It still misses indirect expressions ("ab kya faayda", "sab khatam ho
gaya") that a person would catch.

**We need you to:**
1. Review the trigger phrases — especially the Hindi and Hinglish, which need a native
   speaker as much as a clinician.
2. **Verify the Tele-MANAS number (14416).** A wrong number in a crisis is worse than no
   number. Is it the right first call for rural users, or is there a faster state service?
3. Decide: should a safeguarding trigger **also** run physical triage? Someone who has
   swallowed pesticide needs both a crisis response and an ambulance. DS-031 would fire
   on the same text, but we currently return no colour. Is that right?

### CR-006 — Clarification questions

**Config:** `configs/questions.yaml` · **Status:** `draft_needs_clinician_signoff`

15 questions, asked only when the answer could change the colour (a "near miss" rule).
Budget: 3 questions, 90 seconds.

**We need you to:** check these are the right questions and the right wording. They must
be answerable by a frightened family member, not a clinician. Also: three of them are
phrased positively with `invert: true` ("is the person awake?" where NO means unconscious
is present), because asking "is the person unconscious?" invites a confused answer.
Inverted logic is a classic bug source — is the trade worth it?

### CR-007 — Facility capability requirements

**Config:** `configs/facilities_sample.yaml` · **Status:** `FAKE_SAMPLE_DATA_DO_NOT_DEPLOY`

The facilities themselves are **invented** and clearly labelled as such. What needs
review is the mapping from situation to required capability: snakebite → antivenom,
poisoning → emergency, pregnancy → obstetric care.

**We need you to:** confirm that mapping, and tell us whether the system should say
"call ahead and confirm antivenom is in stock" (it currently does, because stock-outs
are common). Also: distances are straight-line, not by road — acceptable as a first
version if clearly labelled?

| ID | Item | Config file | Source | Status | Reviewer | Date |
|---|---|---|---|---|---|---|
| CR-005 | Self-harm triggers, crisis actions, Tele-MANAS number | `configs/safeguarding.yaml` | `source: TODO` — helpline numbers must be re-verified | `draft_needs_clinician_signoff` | — | — |
| CR-006 | 15 clarification questions, 3 with inverted logic | `configs/questions.yaml` | `source: TODO` | `draft_needs_clinician_signoff` | — | — |
| CR-007 | Situation → required facility capability | `configs/facilities_sample.yaml` | `source: TODO` | `draft_needs_clinician_signoff` | — | — |
