# Phase 4 — The screening model

**Date:** 2026-09-24 · **Status:** complete (pipeline verified; no meaningful results)

---

## What this phase was for

`screen(record) -> ScreeningResult`: text in, colour and evidence out, deterministically.
This is where the RQ1/RQ2 ablation finally becomes runnable — the same record encoded
three ways (`none` / `vitals` / `danger_signs`) and nothing else changed.

---

## What was built

| File | What it does |
|---|---|
| `core/screen.py` | `screen()` — prompt, model, calibrate, override, evidence. |
| `core/calibrate.py` | Temperature scaling and the GREY threshold, validation-only. |
| `model/heads.py` | CORAL ordinal head, evidential Dirichlet head, cost-sensitive loss. |
| `model/encoder.py` | `TriageModel`, `TransformerPredictor`, `StubPredictor`, `ModelConfig`. |
| `model/train.py` | Training loop: seeded, gradient accumulation, validation selection. |
| `model/device.py` | CUDA → MPS → CPU. |
| `configs/model.yaml` | Encoder, head, cost ratio, abstention targets. |
| `scripts/train_model.py` | Train under one ablation arm. |
| `scripts/fetch_model.py` | Download an encoder deliberately. |

Tests: **291 passed**, lint clean.

All three encoder IDs were verified to exist on huggingface.co before use:
`google/muril-base-cased`, `ai4bharat/indic-bert`, `dmis-lab/biobert-v1.1`. MuRIL is the
default — our input is Hindi/Hinglish, which BioBERT cannot read at all.

---

## It actually trains

Verified end to end on the demo data with a tiny stand-in encoder
(`google/bert_uncased_L-2_H-128_A-2`, ~17 MB) so the pipeline could be checked without
downloading MuRIL:

```
device: mps (Apple Silicon)
  epoch 1/2  train 10.1129  val 8.1131
  epoch 2/2  train 7.4720  val 7.5059
  temperature:     10.000  (fitted on val)
  GREY threshold:  0.427
  achieved RED sensitivity: 1.000 (target 0.95)
  ! temperature hit the upper bound (10.0)
  ! fitted on only 36 validation records — too few to calibrate on
```

Loss falls, validation selection works, calibration runs. **That is all this shows.**
RED sensitivity of 1.000 is the Phase 2 trap again — on a 52%-RED demo, predicting RED
for everything scores perfectly. The warnings are the honest part of that output.

All three ablation arms run (`--knowledge none | vitals | danger_signs`).

---

## The four decisions worth understanding

### 1. The model lives outside the core

Hard Rule 1 forbids the core importing "anything that calls the internet", and
`transformers` does — `from_pretrained` downloads weights on a cache miss. But local
inference is exactly the deterministic offline computation the rule exists to protect.

The seam: **running** a loaded model is deterministic and offline; **loading** one is a
network call in the middle of a screening decision. So `core/screen.py` declares a
two-line `Predictor` protocol, and all the transformers code lives in the new
`gramsaathi.model` package. `tests/test_architecture.py` now fails the build if anything
under `core/` imports transformers or calls `from_pretrained`.

Belt and braces: `local_files_only=True` by default, so a cache miss raises rather than
downloading silently. `scripts/fetch_model.py` makes downloading a deliberate act.

This also pays off in Phase 6 — the core carries no transformers dependency onto a
phone. (D-020)

### 2. The override runs AFTER abstention

The order in `screen()` is: model → calibrate/abstain → override.

So a case the model was unsure about, where a RED danger-sign rule matched, comes out
**RED** — not GREY. Verified:

```
snakebite, model maximally unsure  -> level=RED   (note: "model abstained ... DS-030 forced RED")
no rule matches, model unsure      -> level=GREY
```

If abstention ran last, uncertainty could bury a danger sign and the system would answer
"not sure" about a snakebite. Uncertainty is a reason to escalate, never a reason to
suppress evidence. (D-022)

### 3. Hard Rule 8 is enforced by a function signature

`fit_on_validation(val_logits, val_labels, ...)` has **no parameter** through which test
data could arrive, and a test asserts its exact signature.

That rule does not break by decision. It breaks when a `fit(...)` call is handed the
wrong array during a late-night experiment, after which test has silently become
validation. A function that cannot accept test data cannot be given it. The returned
`Calibration` also records `fitted_on="val"` and `n_fitted`. (D-021)

### 4. CORAL, because the ordering has to be real

GREEN < YELLOW < RED is ordered, and a plain three-way classifier treats "GREEN called
RED" and "GREEN called YELLOW" as equally wrong.

CORAL learns two cumulative questions — "at least YELLOW?", "at least RED?" — sharing one
weight vector. The sharing is what guarantees the model cannot output P(≥RED) greater
than P(≥YELLOW). An unconstrained classifier can, and both the abstention threshold and
the escalate-only override assume the ordering is real. There is a test for exactly this.

The evidential Dirichlet head stays available because it distinguishes "borderline" from
"never seen anything like this" — which matters when the input is a language the training
data never contained, the likeliest failure mode of this whole system. (D-024)

---

## A bug the end-to-end run caught

The first `screen()` call on the build plan's worked example returned **all three
concepts denied**, and produced GREEN for a case that should be RED.

The behaviour was correct; the schema was wrong. `PatientRecord` had no field saying who
the patient is relative to the speaker, so experiencer resolution defaulted to "self" and
correctly read "Papa ke seene mein dard hai" as somebody else's symptom.

Phase 3 passed the same example by supplying `PatientContext` **by hand**, which quietly
hid the gap. Only running the whole path on a real record exposed it. `narrator_relation`
is now a schema field, round-tripped through parquet. (D-023)

Worth remembering for later phases: a component test that constructs its own inputs can
pass while the assembled system fails.

---

## The cost ratio is now the sharpest open question

`configs/model.yaml` sets under-triage as **4× worse** than over-triage, and the penalty
scales with the ordinal gap:

| Truth | Predicted | Cost |
|---|---|---|
| RED | GREEN | **8** |
| RED | YELLOW | 4 |
| GREEN | RED | 2 |

**4:1 is our choice, not a validated value**, and it is the single knob trading missed
REDs against unnecessary referrals. Both sides cost something real: a missed RED can kill
someone; an unnecessary referral costs a family a day's wages and a bus fare, burns the
ASHA worker's credibility, and consumes PHC capacity someone else needed.

Registered as **CR-004**. It pairs with CR-003 (does a GREY on a true RED count as a
missed RED?), which shapes the same trade from the measurement side.

---

## How to run it

```bash
uv run python scripts/fetch_model.py                       # download MuRIL once
uv run python scripts/train_model.py --knowledge danger_signs
uv run python scripts/train_model.py --knowledge none --epochs 1
make test
```

Without a cached encoder the training script stops and tells you the exact command to
run, rather than starting a 900 MB download you did not ask for.

---

## What is still a placeholder or draft

- **No real training run.** The pipeline check used a 17 MB stand-in encoder. MuRIL has
  not been downloaded or trained, because the demo data cannot support a conclusion
  either way.
- **The demo cannot calibrate anything.** 36 validation records, zero GREEN. The
  threshold fitted on it is meaningless, and the code says so on every run.
- **Temperature pins at its upper bound** on demo data — the model is more overconfident
  than scaling can fix. Expected with 118 training records; worth rechecking on real data.
- **CR-004 unanswered** — the cost ratio.
- **The evidential head is implemented and tested but never trained.** Comparing it
  against CORAL is a Phase 9 ablation.
- **No RQ1/RQ2 numbers.** All three arms *run*; none produces a number worth reporting.
  That needs KTAS or full MIMIC.
- **`StubPredictor`** exists so the pipeline can be tested without a download. It is
  flagged `is_stub` and must never appear in a reported metric.

---

## Next

Phase 5 — the agentic layer: four bounded agents (intake, verify, referral, followup)
plus safeguarding, each with a deterministic fallback, wired with LangGraph, every step
logged to `logs/audit.jsonl`.

Hard Rule 2 becomes live there: agents may only escalate or set GREY, enforced by a
code-level clamp with adversarial property tests — not by asking the LLM nicely.
`core/labels.more_severe()` and the override pattern from this phase are what that clamp
will be built on.

Ollama is installed (0.34.0) but `llama3.1:8b` has not been pulled. `run_session.py` must
work with Ollama running **and** stopped.
