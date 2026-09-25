# Design Decisions

One entry per significant choice: what we decided, what else we considered, and why.
Newest last. Clinical decisions do **not** belong here — they go in `CLINICAL_REVIEW.md`.

---

## D-001 — Python 3.11 managed by `uv`

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** Pin the project to Python 3.11 and let `uv` install and manage that
interpreter in a project-local `.venv/`.

**Alternatives considered:**
- Use the machine's existing Python 3.13 / 3.14 — rejected: several dependencies we
  need later (medspaCy, scispaCy, torch builds, onnxruntime) lag new Python releases,
  and spaCy pins are already the tightest constraint in this stack.
- Use the anaconda 3.13 environment — rejected: shared with the user's other work, so
  a dependency conflict here would break something unrelated.
- `venv` + `pip` — kept as the documented fallback if `uv` is unavailable.

**Why:** `uv` fetches its own 3.11 without touching the system or anaconda Python, so
the project is reproducible and isolated. `make setup` is then a single command on any
machine.

---

## D-002 — Hard Rule 1 enforced by AST scan, not by convention

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** `tests/test_architecture.py` parses each file in `src/gramsaathi/core/`
into an abstract syntax tree and fails the build on any forbidden import.

**Alternatives considered:**
- Grep for import strings — rejected: false positives on comments and docstrings, and
  it misses imports written unusually.
- Import-time guards / a custom import hook — rejected: heavier, and it only catches a
  violation when that code path actually runs.

**Why:** The determinism of the core is a safety property. A property that only holds
because everyone remembered it is not a property. The AST scan catches a violation at
`make test` time, including imports hidden inside a function body. The file also
contains a test-of-the-test so an empty `core/` cannot make it vacuously pass.

---

## D-003 — Dependencies added per phase, not up front

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** `pyproject.toml` carries only what Phases 0–2 need. torch, transformers,
medspaCy, langgraph, onnx and fastapi are added in the phase that introduces them.

**Alternatives considered:** install everything now — rejected.

**Why:** Two reasons. Practically, medspaCy and scispaCy pin different spaCy versions
(see CLAUDE.md gotchas), so resolving them before we know which we need invites a
conflict we cannot yet evaluate. Organisationally, a small environment installs fast
and keeps `make setup` reliable on a laptop.

---

## D-004 — Temporal split deferred until full MIMIC arrives

**Date:** 2026-09-22 · **Phase:** 0 (implemented in Phase 1)

**Decision:** Phase 1 ships a patient-grouped random split with a fixed seed. A
temporal split is added once full MIMIC-IV-ED is approved.

**Why:** The demo has ~100 patients over a narrow window — a temporal split on it would
produce splits too small to mean anything. Patient grouping (no patient in two splits)
is the property that matters now; temporal holdout is the stronger test we add when
there is enough data to support it.

---

## D-005 — Splits assign patients by hash, not by shuffle

**Date:** 2026-09-22 · **Phase:** 1

**Decision:** `split_by_patient` maps each `patient_id` through SHA-256 into [0, 1)
and cuts that line at the split fractions.

**Alternatives considered:**
- Shuffle the patient list with a seeded RNG and slice it — the obvious approach.
- scikit-learn's `GroupShuffleSplit` — same behaviour, extra dependency in the path.

**Why:** Two properties a shuffle does not have. (1) *Stability as data grows*: when
full MIMIC arrives, a patient already in the test set stays in the test set, so a model
evaluated on the demo remains comparable to one evaluated later. A shuffle reassigns
everyone the moment the input list changes. (2) *Order independence*: the result does
not depend on the order rows came off disk. Both are tested.

**Cost:** realised split sizes are only approximately the nominal fractions on small
data. Accepted — the printed counts are the truth, and the error shrinks as n grows.

---

## D-006 — KTAS sex encoding is not trusted by default

**Date:** 2026-09-22 · **Phase:** 1

**Decision:** `load_ktas(..., trust_sex_encoding=False)` is the default, so `sex` loads
as `None` until the encoding is confirmed.

**Alternatives considered:** assume 1=female, 2=male (the common convention) and note it
in the data card — rejected.

**Why:** The Kaggle download does not document the encoding. If the guess is inverted,
the error is silent, systematic and correlated with the label, and it would corrupt any
sex-conditional danger-sign rule (pregnancy rules especially) in a way no test would
catch. A missing field is honest and Hard Rule 7 already tells us how to handle it; a
wrong field is not recoverable after the fact. Flip the flag once confirmed against the
dataset's paper.

---

## D-007 — Implausible vitals are dropped, never repaired

**Date:** 2026-09-22 · **Phase:** 1

**Decision:** `_plausible()` discards values outside wide physiological ranges (e.g.
heart rate outside 20–250), leaving the field missing.

**Alternatives considered:** clip to the range boundary; impute the median; keep as-is.

**Why:** Clipping and imputation both invent a number, which Hard Rule 7 forbids;
worse, a clipped value looks like a real measurement to everything downstream. Keeping
a heart rate of 900 lets a recording error drive a triage decision. Dropping leaves the
field missing, which the prompt builder already handles correctly by omission.

The ranges are deliberately **wide**: the goal is removing the impossible, not
normalising away the abnormal. An abnormal vital is the signal we want.

---

## D-008 — GREY is not orderable

**Date:** 2026-09-22 · **Phase:** 1

**Decision:** `core.labels.rank()` raises `ValueError` on GREY, and `PatientRecord`
rejects GREY as a label.

**Alternatives considered:** give GREY a rank (0, or between YELLOW and RED) so that
`max()` always works.

**Why:** GREY means "the system abstained", which is a different kind of answer from a
severity, not a point on the scale. Any rank we picked would be wrong somewhere: rank 0
would let Hard Rule 2's `max()` clamp silently turn a RED into a GREY; a high rank would
make abstention look like escalation in every metric. Raising forces each call site to
handle abstention explicitly, which is what we actually want.

---

## D-009 — `.gitignore` data exclusion is anchored to the repo root

**Date:** 2026-09-22 · **Phase:** 1

**Decision:** The dataset exclusion is `/data/`, not `data/`, and
`tests/test_repo_hygiene.py` fails if any file under `src/`, `tests/`, `scripts/` or
`configs/` is excluded by an ignore rule.

**What happened:** Phase 0 wrote `data/`. In gitignore syntax a pattern with no leading
slash matches a directory of that name **at any depth**, so it also matched
`src/gramsaathi/data/` — the entire data package was silently excluded from git.
Everything imported, every test passed, and `make lint` was clean, because the files
were present on disk. The loss would only have appeared on a fresh clone, probably
weeks later.

**Why the test and not just the fix:** the failure mode is *silent success*. Nothing in
a normal workflow reveals it, so the fix needs a guard that does. The guard checks for
files that are **ignored**, not files that are merely untracked — a newly written file
is legitimately untracked until staged, but a source file matching an ignore pattern is
always a bug. Verified by reintroducing the bug and watching the test name all six
affected files.

**Also worth noting:** `data/` being ignored is itself a DATA RULES requirement, so the
same test asserts the root `data/` directory *is* still ignored. Fixing one must not
break the other.

---

## D-010 — Temperature unit is decided per value, not per column

**Date:** 2026-09-22 · **Phase:** 1 (found when the real demo data arrived)

**Decision:** `_normalise_temperature()` treats a reading below 50 as Celsius and at or
above 50 as Fahrenheit, rather than converting the whole column.

**What we found:** MIMIC-IV-ED documents `triage.temperature` as Fahrenheit, and Phase 1
converted on that basis. Loading the real demo showed the column minimum was **36.5** —
a Celsius value sitting among 195 Fahrenheit ones. The blanket conversion turned it into
2.5 °C, which the plausibility filter then discarded as impossible.

**Why this mattered more than one lost row:** the failure is silent and *biased*. A
Celsius-recorded fever of 38.9 converts to 3.8 and disappears, so blanket conversion
preferentially deletes exactly the febrile patients the danger-sign rules care about.
On the demo that is one record; on full MIMIC-IV-ED (~425k stays) it could be thousands,
and nothing in the output would have indicated a problem.

**Why the per-value rule is safe:** the two plausible ranges do not overlap. A human body
temperature in Celsius is roughly 25–45; the same range in Fahrenheit is 77–113. Any real
reading falls unambiguously on one side of 50, so there is no case where the rule has to
guess.

**Alternatives considered:** trust the documentation and drop the odd values — rejected,
that is the silent-bias behaviour above. Infer the unit per dataset from the column
median — rejected, it gets the majority right and every minority row wrong, which is the
same failure in a different shape.

**General lesson, worth repeating in later phases:** the plausibility filter *masked*
this bug by quietly removing its evidence. Filters that discard bad values should be
paired with a look at what they discarded — which is why `build_dataset.py` now prints
coverage counts per vital.

---

## D-011 — Baseline vitals enter as text, not as numeric features

**Date:** 2026-09-22 · **Phase:** 2

**Decision:** The TF-IDF baseline reads the same prompt string the real model will read,
so vitals appear as words ("heart rate 110 bpm") and 110 is a token, not a number.

**Alternatives considered:** dense numeric vitals features appended to the TF-IDF matrix.
Rejected, because sklearn needs a value in every cell and every option for filling the
missing ones is bad here: imputation is forbidden by Hard Rule 7, and binning into
low/normal/high requires clinical thresholds no clinician has signed off.

**Why:** the failure direction is the safe one. Representing a number as a token
*understates* how much vitals help, so RQ1's "how much is lost without vitals" comes out
as a conservative estimate rather than an inflated one. Overstating the vitals advantage
would overstate our own contribution, since danger-sign prompts are the thing meant to
replace them.

**Confirmed by reading KUTS** (docs/kuts_notes.md): KUTS's own model ignores its numeric
vitals arguments entirely and sees vitals only as prompt text. So this is not a
simplification of the reference method — it is what the reference method does.

---

## D-012 — Evaluating on the test split requires an explicit flag

**Date:** 2026-09-22 · **Phase:** 2

**Decision:** `run_experiment` refuses `eval_split: test` unless called with
`allow_test=True`, and `scripts/report.py` only passes that when given `--allow-test`.
The shipped config points at `val`, and a test asserts that it does.

**Alternatives considered:** rely on remembering. Rejected.

**Why:** Hard Rule 8 says the abstention threshold is calibrated on validation and never
on test. The realistic way that rule breaks is not a deliberate decision — it is glancing
at test numbers while tuning, a few times, until something works, after which the test
split has silently become a validation split and the reported generalisation is fiction.
A flag makes each look a deliberate act.

---

## D-013 — `missed_red_rate` is never reported without `over_referral_rate`

**Date:** 2026-09-22 · **Phase:** 2

**Decision:** The report table always carries both, and the metrics module documents why.

**Why:** demonstrated by our own majority-class baseline on the MIMIC demo. Because 52%
of records are RED, it predicts RED for everyone and scores a **perfect
`missed_red_rate` of 0.000 and RED sensitivity of 1.000** — while referring 44% of
patients who did not need it. A single safety number is trivially gamed by a useless
model. The pair is not.

This is also why the majority baseline is worth keeping rather than deleting as trivial:
it is the concrete demonstration that the headline metric needs its counterweight.

---

## D-014 — numpy pinned below 2 so medspaCy's declared constraints are respected

**Date:** 2026-09-22 · **Phase:** 3

**Decision:** `numpy<2`, giving spaCy 3.7.5 + medspaCy 1.3.1 + thinc 8.2.5 — the
combination every package actually declares support for.

**What happened:** installing medspaCy into the numpy-2 environment from Phase 2 crashed
on import with `ValueError: numpy.dtype size changed`, the classic ABI break from a thinc
wheel compiled against numpy 1.x. Upgrading to spaCy 3.8.16 fixed the crash and ConText
worked — but medspaCy 1.3.1 pins `spacy<3.8`, so that combination was only reachable by
overriding a constraint the maintainers set deliberately.

**Alternatives considered:**
- Force spaCy 3.8 and ignore medspaCy's pin. Rejected: it worked in the cases we tried,
  which is exactly how this kind of thing hides. A silent behavioural difference in an
  assertion engine would produce wrong *clinical* output, not a crash.
- Drop medspaCy and write our own ConText. Genuinely tempting — we supply all our own
  rules anyway, and a lighter core helps Phase 6's on-phone target. Rejected for now
  because medspaCy is the reference implementation of ConText and citing it is worth
  more than the dependency costs. Revisit at Phase 6 if spaCy proves too heavy to ship.

**Why:** the whole Phase 2 test suite (111 tests) passes unchanged on numpy 1.26.4, and
pandas 3.0.6 and scikit-learn 1.9.1 both work with it, so the cost today is zero.

**Cost to watch:** this pins the project to numpy 1.x. PyTorch and onnxruntime both
support it, so Phases 4 and 6 are fine, but if a later dependency requires numpy 2 we
will have to revisit — most likely by dropping medspaCy, per the alternative above.

---

## D-015 — Composite (site + sensation) concepts alongside phrase matching

**Date:** 2026-09-24 · **Phase:** 3

**Decision:** A concept may also be defined as a body **site** plus a **sensation**
occurring within a token window, in either order.

**What forced it:** the build plan's own worked example. "Papa ke seene mein **subah
se** bhaaripan hai" puts "since morning" between the site and the sensation, and a
contiguous phrase list missed the chest pain entirely. Enumerating every possible
interposition is hopeless; a proximity window is not.

**The false positive it invited, and the fix:** a naive window matched chest_pain in
"pet mein dard hai lekin seena theek hai" — pain in the *abdomen*, chest explicitly
fine — because "dard" happened to fall within five tokens of "seena". Each sensation is
now assigned to its **nearest** site across all composites, which puts "dard" with "pet
mein" where it belongs. Tested both ways.

**Why not just a model:** a lexicon miss is a one-line fix a reviewer can make and whose
effect is visible. That property is worth more here than raw coverage.

---

## D-016 — A negation trigger inside a PHRASE concept does not negate it

**Date:** 2026-09-24 · **Phase:** 3

**Decision:** A ConText modifier whose trigger lies inside a concept span is ignored —
but only when the concept was matched as a **phrase**, not when it was assembled as a
composite.

**What forced it:** the natural Hinglish for an IMNCI general danger sign is "doodh
nahi pi raha" (not drinking milk). The concept *is* the inability, and its lexicon entry
contains "nahi". Off-the-shelf ConText marks it NEGATED and the danger sign silently
disappears — a RED-level failure producing no error and no log line.

**Why it is restricted to phrase matches:** the opposite case exists too. In "khoon nahi
beh raha" the concept is assembled from a substance and a flow verb, and the "nahi"
between them is a genuine denial that must apply. The distinction is whether the
negation is part of the concept's *definition* (phrase, written that way deliberately)
or incidental filler inside a window (composite). Both directions are tested.

---

## D-017 — A BACKWARD trigger modifies only its nearest concept

**Date:** 2026-09-24 · **Phase:** 3

**Decision:** medspaCy's token-window scope is narrowed for BACKWARD triggers so that
each one applies to the single closest preceding concept. FORWARD triggers keep the
standard scope.

**What forced it:** the worked example again. In "saans phool rahi hai, bukhar nahi
hai", the trailing "nahi hai" reached back over *both* symptoms and denied the
breathlessness as well as the fever — turning a RED presentation into nothing at all.

**Why the asymmetry is right:** Hindi negation denies the thing immediately before it.
English forward negation genuinely does distribute — "no fever or cough" denies both —
so narrowing it would introduce the opposite error. ConText's window is the right tool
for English and too blunt for Hindi, which is precisely the gap this project is about.

---

## D-018 — An unknown demographic blocks a rule rather than waving it through

**Date:** 2026-09-24 · **Phase:** 3

**Decision:** If a rule requires age under 5 and the age is `None`, the rule does **not**
fire. Same for pregnancy.

**Alternatives considered:** fire anyway and let a human sort it out — safer-looking,
since these are escalating rules.

**Why rejected:** firing on unknown age means treating "we do not know" as "yes", which
is imputation by another name (Hard Rule 7). It also makes the audit trail dishonest:
the log would say a child danger sign fired without anyone ever recording a child.

**The cost is real and must be stated in the paper:** MIMIC-IV-ED has no age column, so
on MIMIC data **no IMNCI child rule can ever fire**. Any evaluation of the child rules
needs a different dataset or field data.

---

## D-019 — The negation stress set is assistant-written, and labelled as such

**Date:** 2026-09-24 · **Phase:** 3

**Decision:** Ship `evalsets/negation_stress.csv` (66 items), with a prominent provenance
warning in `evalsets/README.md` and in the demo script's own output.

**The tension:** CLAUDE.md says never to put synthetic or LLM-generated text into a test
set. These items were drafted by the assistant. The build plan asks for them.

**Why ship it anyway:** the alternative is no negation testing until a native speaker is
available, which is worse. As a **regression** test it is genuinely valuable — it caught
three real bugs on its first run (bleeding and snakebite missed when "nahi" was
interposed; the inflected family word "bache" unrecognised).

**Why it is not an accuracy measurement:** the same assistant wrote the lexicon *and* the
test items, so it can only contain phrasings that were already thought of. It measures
internal consistency. It scores 100%, and that number means the system is
self-consistent — not that it understands how people speak. The README lists what has to
happen before it becomes a real evaluation set, the key item being items transcribed
from real ASHA conversations rather than derived from the lexicon.

---

## D-020 — Model loading lives outside the core, behind a Protocol

**Date:** 2026-09-24 · **Phase:** 4

**Decision:** `gramsaathi.core` may *run* a model but never *fetch* one.
`core/screen.py` defines a two-line `Predictor` protocol; the transformers code lives in
the new `gramsaathi.model` package. `tests/test_architecture.py` now fails the build if
anything under `core/` imports `transformers`/`huggingface_hub` or calls
`from_pretrained`.

**The tension:** Hard Rule 1 forbids the core importing "anything that calls the
internet". `transformers` does — `from_pretrained` downloads weights on a cache miss.
But local inference is exactly the deterministic offline computation the rule is meant
to protect.

**Why the seam is where it is:** *running* a loaded model is deterministic and offline;
*loading* one is a network call that would happen in the middle of a screening decision.
Splitting on that boundary keeps the rule meaningful instead of either gutting it or
banning the model outright. It also pays off in Phase 6: the core has no transformers
dependency to carry onto a phone.

**Belt and braces:** `build_model` passes `local_files_only=True` by default, so a cache
miss raises instead of silently downloading. `scripts/fetch_model.py` makes downloading a
deliberate, separate act.

---

## D-021 — Calibration takes validation arrays and nothing else

**Date:** 2026-09-24 · **Phase:** 4

**Decision:** `fit_on_validation(val_logits, val_labels, ...)` has no parameter through
which test data could arrive, and a test asserts its exact signature.

**Why by signature rather than by comment:** Hard Rule 8 says the abstention threshold is
calibrated on validation, never test. That rule does not break by decision — it breaks by
a `fit(...)` call that happens to be handed the wrong array during a late-night
experiment. A function that cannot accept test data cannot be given it.

The returned `Calibration` also carries `fitted_on="val"` and `n_fitted`, so a threshold
can always be traced to the data that produced it.

---

## D-022 — The danger-sign override runs AFTER abstention

**Date:** 2026-09-24 · **Phase:** 4

**Decision:** `screen()` runs model -> calibrate/abstain -> override. A GREY case that
matched a RED rule comes out **RED**, not GREY.

**Alternatives considered:** override first, then abstain. Rejected.

**Why:** the override exists to catch what the model missed, so it must be able to rescue
a case the model was unsure about. If abstention ran last, uncertainty could bury a
danger sign — the system would answer "not sure" about a snakebite. That is precisely
backwards: uncertainty is a reason to escalate, never a reason to suppress evidence.

The override is applied to the model's *underlying* best guess rather than to GREY,
because GREY has no severity to escalate from (D-008). When this happens the result
carries an explicit note saying the model abstained and which rule forced the level.

---

## D-023 — `PatientRecord.narrator_relation`

**Date:** 2026-09-24 · **Phase:** 4

**Decision:** Added `narrator_relation: str = "self"` to the record schema, round-tripped
through parquet, and passed into the assertion engine by `screen()`.

**What forced it:** the first end-to-end `screen()` run on the build plan's worked
example returned **all three concepts denied**. The record had no field saying the
patient was the father, so experiencer resolution defaulted to "self" and correctly read
"Papa ke seene mein dard hai" as somebody else's symptom — and discarded a RED.

The behaviour was right; the schema was missing the input it needed. CLAUDE.md says the
intake form records who the patient is, and now the record does too.

**Worth noting:** this only surfaced because the worked example was run end to end.
Phase 3 passed it by supplying `PatientContext` by hand, which quietly hid the gap.

---

## D-024 — CORAL ordinal head as the default

**Date:** 2026-09-24 · **Phase:** 4

**Decision:** Default head is CORAL (shared weight vector, one bias per cut point). The
evidential Dirichlet head is available via config.

**Why ordinal at all:** GREEN < YELLOW < RED is ordered, and a plain three-way classifier
treats "GREEN called RED" and "GREEN called YELLOW" as equally wrong.

**Why CORAL specifically:** the shared weights guarantee the cumulative probabilities
stay ordered — the model cannot output P(>=RED) greater than P(>=YELLOW). An
unconstrained classifier can, and both the abstention threshold and the escalate-only
override assume the ordering is real. Tested directly.

**Why the evidential head stays available:** it distinguishes "borderline" from "never
seen anything like this", which a softmax cannot. That matters when the input is a
language the training data never contained — the likeliest failure mode of this whole
system. KUTS uses the same construction (docs/kuts_notes.md), minus the calibration.

---

## D-025 — Safeguarding is deterministic and runs before everything

**Date:** 2026-09-25 · **Phase:** 5

**Decision:** The self-harm check is plain substring matching against a config list, runs
as the first node in the session graph, and can end the session on its own. No LLM is
involved, and a test asserts the class contains no LLM references.

**Why not use the LLM:** it would be better at catching indirect expressions of distress.
But an LLM that is down, slow, or having a bad sample fails *silently*, and this is the
one path where silent failure is least acceptable. A blunt list that always runs beats a
subtle judgement that sometimes does not.

**Why no colour:** returning RED would push an ASHA worker toward an ambulance when what
is needed is a person staying on the line. Hard Rule 9 says this exits triage, and
"exits" has to mean no colour, not a colour plus a note.

**Deliberately biased toward false positives:** a wrongly-triggered safeguarding path
costs a conversation; a missed one can cost a life.

---

## D-026 — Questions are selected deterministically; the LLM only phrases

**Date:** 2026-09-25 · **Phase:** 5

**Decision:** `find_near_misses` + `select_questions` choose which questions to ask, in
code. The LLM is not consulted about selection.

**Why:** which question to ask is a safety-relevant decision — it determines what evidence
the system gets — and it should not change because a model sampled differently. With
Ollama down, the scripted tree is not a degraded mode; it asks the same questions in the
same order.

**Near misses are the whole idea:** a rule with some conditions satisfied and one missing
identifies the only question whose answer can change the colour. Ranking by the severity
of the rule that would complete means a budget of three is spent on the ones that could
reveal a RED.

---

## D-027 — An unparseable reply keeps the core level; an invalid level sets GREY

**Date:** 2026-09-25 · **Phase:** 5

**Decision:** Garbage from the model (no JSON at all) is treated as "verification did not
happen" and the core level stands. A well-formed reply naming a level we do not recognise
sets GREY.

**Why the distinction:** garbage is the same situation as the LLM being down, and that
already keeps the core level — verification is an *additional* safety net, never a
prerequisite for an answer. Forcing GREY on garbage would let a flaky model push every
case to a human, swamping the CHO and teaching workers to ignore GREY.

A reply that is well-formed but meaningless is different: the model *did* answer, so we
cannot call it "no verification". We treat it as an unusable one and route to a person.

---

## D-028 — `StubPredictor` must hash explicitly, not use `hash()`

**Date:** 2026-09-25 · **Phase:** 5

**Decision:** `StubPredictor` derives its per-prompt seed with SHA-256 rather than
`hash()`.

**What happened:** it originally used `abs(hash((seed, prompt)))`. Python salts string
hashing per process, so the "deterministic" stub returned different logits on every run.
Tests passed individually and failed in the full suite, and in one run the stub produced
GREY, which surfaced a second bug (below). This is the same mistake D-005 fixed in the
splitter — a reminder that `hash()` is never right for anything that must be reproducible.

**The second bug it exposed:** `VerificationResult.clamped` called
`more_severe(core_level, agent_level)` without guarding against a GREY core, and
`more_severe` refuses to rank GREY (D-008). Both fixed; the flakiness is what led to it.

---

## D-029 — Resource state is confined to the referral agent

**Date:** 2026-09-25 · **Phase:** 5

**Decision:** Facility lists, opening hours, distances and capabilities are read only by
`agents/referral.py`. A test walks the AST of every file in `core/` and fails if any of
them imports it.

**Why:** Hard Rule 5. How sick someone is cannot depend on how busy the hospital is. The
colour is decided first; where to go is a separate question answered afterwards. Keeping
them in different modules, with a test enforcing it, means the coupling cannot creep back
in through a convenient import.

The referral agent is also deterministic — choosing a hospital in an emergency is not a
job for a language model, and the answer must be identical with Ollama stopped.

---

## D-030 — Dynamic INT8 quantisation, for now

**Date:** 2026-09-25 · **Phase:** 6

**Decision:** `dynamic_int8` is the default scheme — weights quantised ahead of time,
activation scales computed per batch at run time.

**Alternatives considered:**
- **Static quantisation** — faster still, but needs a calibration set that is
  representative of real inputs. Ours would be 64 MIMIC demo patients of clinician-written
  English, which is not representative of Hindi speech from a village. Calibrating on
  that would bake in the wrong activation ranges and we would not find out until the
  field. Revisit when there is real data.
- **Float16** — roughly 2x, poorly supported on cheap ARM CPUs, and 2x is not enough
  (see below).
- **QAT** — the best accuracy, but it requires a full retraining loop and we have no
  trained model yet. A Phase 9 comparison if the INT8 accuracy cost proves material.

**Why:** dynamic needs no calibration data, which is exactly the constraint we are under,
and the build plan names it as the starting point. `QuantType.QInt8` rather than QUInt8
because signed is the better-supported path on ARM.

---

## D-031 — The CORAL head adds its cut points explicitly, not by broadcasting

**Date:** 2026-09-25 · **Phase:** 6

**Decision:** `CoralHead.forward` expands the projection to (batch, 2) before adding the
cut points, instead of relying on PyTorch broadcasting.

**What happened:** the original `self.projection(pooled) + self.cut_points` is correct
PyTorch and exports to ONNX as a MatMul followed by an Add. onnxruntime's INT8 quantiser
recognises that pattern as a fused bias — and then fails at run time, because the "bias"
has 2 elements while the MatMul produces 1 column:

    bias tensor's element count must equal B's last dimension (1), but got 2

**Why it matters beyond the fix:** this is a Phase 4 design decision (shared weights, one
bias per cut point — the thing that guarantees the ordering) colliding with a Phase 6
deployment constraint. It could only be found by actually quantising, which is an argument
for building the edge pipeline early rather than at the end.

A test asserts the expand is a pure refactor — same numbers, different graph — and another
runs a quantised CORAL model to catch a regression.

---

## D-032 — Model size must include ONNX external-data sidecars

**Date:** 2026-09-25 · **Phase:** 6

**Decision:** `file_size_mb` sums every file sharing the model's stem, not just the
`.onnx`.

**What happened:** ONNX stores large tensors in a separate `.data` file beside the graph,
and torch 2.14's exporter does this for models of any size. The first benchmark run
reported **0.0 MB** for a 17 MB model, because the `.onnx` file is 26 KB of structure and
every weight lives in the sidecar.

**Why this one is worth recording:** the headline deliverable of Phase 6 is a size table.
A measurement error of 600x in the one number the phase exists to produce would have
gone straight into the paper looking like a spectacular result. The benchmark now also
flags any model reporting under 0.01 MB as implausible.

---

## D-033 — Compression is measured on architecture, and labelled as such

**Date:** 2026-09-25 · **Phase:** 6

**Decision:** `scripts/compress.py --architecture-only` builds the model from its config
with random weights, and reports size and latency while showing accuracy as unmeasured.

**Why this is legitimate:** an INT8 model occupies the same bytes and executes the same
kernels whether its weights were trained or randomised. Size and latency are properties of
the architecture; only accuracy depends on the weights. So the RQ4 size and latency
numbers are real today, and the accuracy delta honestly is not.

**Why it was necessary:** the MuRIL download (≈900 MB) stalled at zero bytes on this
connection. Waiting would have blocked the phase on bandwidth for numbers that do not
depend on the weights anyway.

**The discipline it requires:** the report prints "RANDOM WEIGHTS — size and latency only"
at the top, and unmeasured accuracy renders as an em dash. A test asserts it never renders
as `0.0%`, because an unmeasured number that looks like a measured bad one is worse than
no number at all.
