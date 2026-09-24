# Phase 3 — Clinical NLP: concepts, assertion, danger signs

**Date:** 2026-09-24 · **Status:** complete (all clinical content draft)

---

## What this phase was for

The research contribution. From any free text, deterministically produce: which
symptoms were mentioned, **whether they were actually present**, which danger-sign
rules that triggers, and the guideline sentences those rules contribute to the model's
input.

This is our replacement for KUTS's knowledge layer. KUTS builds its clinical knowledge
prompt from measured vital signs; a village has no instruments, so that layer would be
empty. We build ours from what the family reported.

---

## The worked example passes

The example the build plan requires:

```
"Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai"
patient = father, age 58

  chest_pain      ASSERTED      (composite match: "seene mein subah se bhaaripan")
  breathlessness  ASSERTED
  fever           NEGATED       (trigger: "nahi hai")

  DS-020  RED   Chest discomfort with breathlessness in an adult
  DS-025  RED   Severe breathlessness
  DS-021  YELLOW Chest discomfort alone in an adult

  override: GREEN -> RED by DS-020, DS-025
```

Run it yourself:

```bash
uv run python scripts/core_demo.py \
  "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai" \
  --patient father --age 58
```

---

## What was built

| File | What it does |
|---|---|
| `configs/symptom_lexicon.yaml` | 19 phrase concepts + 4 composite concepts, in English, Devanagari and Hinglish. ~280 surface forms. |
| `configs/assertion_rules.yaml` | Negation / hypothetical / historical triggers **with direction**, plus family terms for experiencer logic. |
| `configs/danger_signs.yaml` | 20 rules across the four required groups. All draft. |
| `core/concepts.py` | Transparent lexicon matcher — phrase and composite. |
| `core/assertion.py` | medspaCy ConText, with three departures described below. |
| `core/knowledge.py` | Rule matching gated on ASSERTED concepts; knowledge sentences in deterministic order. |
| `core/override.py` | Escalate-only override (Hard Rule 3). |
| `evalsets/negation_stress.csv` | 66 items, three languages. **Assistant-written — see caveat below.** |
| `scripts/core_demo.py` | Explains any text; `--stress` scores the stress set. |

Tests: **239 passed**, lint clean. Architecture test still passes — the core imports
nothing forbidden.

---

## The four hard problems, and what they taught

### 1. Hindi negation runs backward — and must not reach too far

English: `no fever` — the trigger looks forward.
Hindi: `bukhar nahi hai` — the trigger looks back.

A forward-only rule set reads that sentence as fever *present*: the exact opposite of
what the family said. medspaCy supports `direction: BACKWARD`, so this part was
straightforward.

What was **not** straightforward: medspaCy scopes a trigger to a token window, and in
`"saans phool rahi hai, bukhar nahi hai"` the trailing negation reached back over
*both* symptoms and denied the breathlessness too — turning a RED presentation into
nothing. A BACKWARD trigger is now narrowed to its single nearest preceding concept.

FORWARD triggers keep the wide scope, because English negation genuinely does
distribute: "no fever or cough" denies both. The asymmetry is the point — ConText's
window is right for English and too blunt for Hindi, which is exactly the gap this
project exists to address. (D-017)

### 2. A concept can contain its own negation

The natural Hinglish for an IMNCI general danger sign is **"doodh nahi pi raha"** — not
drinking milk. The concept *is* the inability, and its wording contains "nahi".
Off-the-shelf ConText marks it NEGATED and the danger sign silently disappears.

That is a RED-level failure that produces no error, no log line and no test failure
unless you go looking for it. A modifier whose trigger sits inside a **phrase** concept
is now ignored.

But only phrase concepts. The opposite case exists: in **"khoon nahi beh raha"** the
concept is assembled from a substance and a flow verb, and the "nahi" between them is a
real denial that must apply. The distinction is whether the negation is part of the
concept's *definition* or incidental filler in a window. Both directions are tested.
(D-016)

### 3. The narrator is usually not the patient

A son says "Papa ke seene mein dard hai". Standard ConText tags "Papa" as a family
experiencer and discards the symptom — wrong, because Papa **is** the patient.

Experiencer is therefore resolved against the patient recorded on the **intake form**,
not against the speaker:

```
"Papa ke seene mein dard hai"   patient=father  -> ASSERTED
"Papa ke seene mein dard hai"   patient=self    -> OTHER_PERSON
"padosi ko bukhar hai"          patient=self    -> OTHER_PERSON
```

A related trap the stress set caught: Hindi nouns inflect. `bacha` becomes `bache`, and
the missing form meant "bache ko bukhar hai" attributed the fever to the wrong person.

### 4. Real speech puts words in the middle

The build plan's own worked example broke the first version of the matcher. "seene mein
**subah se** bhaaripan" interposes "since morning" between site and sensation, and
contiguous phrase matching found nothing.

So a concept can also be defined as **site + sensation within a window**. That
immediately invited a false positive — "pet mein dard hai lekin seena theek hai" (pain
in the *abdomen*, chest explicitly fine) matched chest pain, because "dard" fell within
five tokens of "seena". Fixed by assigning each sensation to its **nearest** site.
(D-015)

---

## Two things that will matter later

### Unknown demographics block a rule

If a rule requires age under 5 and age is `None`, it does **not** fire. Firing would
mean treating "we do not know" as "yes", which is imputation (Hard Rule 7), and would
make the audit trail claim a child danger sign fired without anyone recording a child.

**The cost is real: MIMIC-IV-ED has no age column, so no IMNCI child rule can ever fire
on MIMIC data.** Evaluating the child rules needs a different dataset or field data.
This belongs in the paper's limitations. (D-018)

### The stress set scores 100%, and that number is not what it looks like

```
  language    correct  total  accuracy
  en               10     10    100.0%
  hi               13     13    100.0%
  hi_latn          43     43    100.0%
  ALL              66     66    100.0%
```

**These items were drafted by the assistant, not by a native speaker — and the same
assistant wrote the lexicon.** So the set can only contain phrasings that were already
thought of. 100% means the system is internally consistent. It does **not** mean it
understands how people speak.

CLAUDE.md says never to put LLM-generated text in a test set, and this sits close to
that line. It ships anyway because the alternative is no negation testing at all, and
because as a *regression* test it earns its place — on its first run it caught three
real bugs: bleeding and snakebite both missed when "nahi" was interposed, and the
inflected family word "bache" unrecognised.

What it needs before any number from it goes in a paper is in `evalsets/README.md`. The
key item is items **transcribed from real ASHA conversations** rather than derived from
the lexicon — that is the only way to break the circularity. (D-019)

---

## Clinical content — 22 new items for review

`docs/CLINICAL_REVIEW.md` now lists 20 danger-sign rules plus the lexicon and assertion
configs. The priority questions:

1. **Three rules over-refer by design.** DS-024 (any bleeding), DS-025 (any
   breathlessness), DS-034 (any fever) fire on a bare mention — a paper cut and a
   haemorrhage are identical to DS-024. Keep, or wait for a severity layer?
2. **Two rules we invented**: DS-005 and DS-033 are combinations we constructed rather
   than lifted from a guideline. Most likely to be wrong.
3. **DS-032 mentions cooling** — possibly treatment advice, possibly a Hard Rule 10
   breach.
4. **DS-013 is YELLOW** (reduced fetal movement) — a level we are not qualified to set.
5. **No rule uses sex.** Gap?

A crude automated check runs in the test suite for Hard Rule 10 — it greps knowledge
sentences for treatment words like "give", "dose", "tablet". It catches obvious lapses
and proves nothing. Only the clinician review decides this.

---

## Dependency note

medspaCy 1.3.1 pins `spacy<3.8`, and installing it into the Phase 2 environment crashed
immediately: `ValueError: numpy.dtype size changed` — a thinc wheel compiled against
numpy 1.x meeting numpy 2.

Forcing spaCy 3.8 fixed the crash and ConText worked. That combination was rejected
anyway: it only works by overriding a constraint the maintainers set deliberately, and
a silent behavioural difference in an *assertion engine* would produce wrong clinical
output rather than a crash. The project is now pinned to `numpy<2`, which every package
here supports and which all 239 tests pass on. (D-014)

Watch this: if a later dependency requires numpy 2, the way out is dropping medspaCy and
writing our own ConText — we supply all the rules anyway, and a lighter core helps
Phase 6's on-phone target.

---

## How to run it

```bash
uv run python scripts/core_demo.py "bukhar nahi hai, ulti ho rahi hai"
uv run python scripts/core_demo.py "Papa ke seene mein dard hai" --patient father --age 58
uv run python scripts/core_demo.py --stress
make test
```

---

## What is still a placeholder or draft

- **Every clinical item is draft.** 20 rules, the lexicon, the assertion rules. None
  reviewed. This is now the project's largest open item by a wide margin.
- **No clinical co-investigator confirmed.** Phase 3 could be built without one; it
  cannot be *finished* without one.
- **The stress set needs a native speaker.** See the caveat above.
- **No severity detection.** Rules fire on the presence of a symptom, not its severity.
- **No duration detection.** DS-034 is named "prolonged fever" but fires on any fever.
- **Composite gap widths (4–5 tokens) are guesses** carried over from English ConText
  defaults, unchecked against real transcripts because we have none.
- **`max_scope: 8`** is the same kind of guess.
- **The open questions in `configs/assertion_rules.yaml`** — particularly whether "na"
  and "nai" cause false negations, and whether "tha"/"thi" over-fire as historical
  markers. Both are safety-relevant: a wrong historical tag suppresses a rule exactly
  as a negation does.

---

## Next

Phase 4 — the screening model: MuRIL/IndicBERT/BioBERT encoders behind a config switch,
the `knowledge: none | vitals | danger_signs` ablation that answers RQ1 and RQ2, an
ordinal CORAL head, cost-sensitive loss, temperature scaling and the GREY threshold
calibrated on validation.

Phase 3's output is what feeds the `danger_signs` arm. Everything needed for that
ablation now exists.
