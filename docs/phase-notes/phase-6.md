# Phase 6 — Edge compression (RQ4)

**Date:** 2026-09-25 · **Status:** complete (size and latency measured; accuracy not)

---

## What this phase was for

RQ4: what is lost by compressing the core to run offline on a cheap phone? Targets from
the build plan: **under 150 MB, under 1 second per screen on CPU.**

---

## The answer, for MuRIL

```
| Model        | Size (MB) | p50 (ms) | p95 (ms) | Agreement | Size OK | Latency OK |
|--------------|-----------|----------|----------|-----------|---------|------------|
| teacher fp32 |     903.7 |      8.4 |     10.0 |     —     |   NO    |    yes     |
| teacher int8 |     226.3 |      6.6 |      7.6 |   100.0%  |   NO    |    yes     |
| student fp32 |     205.3 |      0.6 |      0.7 |     —     |   NO    |    yes     |
| student int8 |      51.5 |      0.6 |      0.7 |     —     |   yes   |    yes     |
```

**The headline: quantisation alone is not enough.** INT8 gives a clean 4.0x — 904 MB down
to 226 MB — and that still misses the 150 MB target by 50%. Distillation is not an
optional extra for this project; it is required to ship at all.

Latency is comfortable everywhere, but see the caveat below about what hardware this was
measured on.

---

## The finding that should shape the work: it's the vocabulary, not the layers

```
WHERE THE PARAMETERS ARE (vocab 197,285)
  embedding table      151.5M  (64.1%)
  12 transformer layers 84.9M  (35.9%)
  total                236.4M   ~946 MB in fp32
```

MuRIL's vocabulary is **197,285 tokens**, because it covers 17 Indian languages including
transliterated text — which is exactly why we chose it. The consequence is that its
embedding table alone outweighs all twelve transformer layers combined.

**So the usual distillation advice — cut layers — attacks the smaller half of the
problem.** Our student works (53.9M parameters, 51.5 MB at INT8) mainly because reducing
the hidden size from 768 to 256 shrinks the *embedding table* by the same factor, not
because it has 4 layers instead of 12.

Even so, the student is still ~94% embedding. The next real lever, if 51.5 MB proves too
big, is **vocabulary pruning**: an ASHA deployment in one district needs Hindi, English
and one or two regional languages, not all 17. That is a Phase 9 experiment worth doing,
and it is a more interesting RQ4 result than "we quantised it".

The script prints this breakdown for whatever encoder you point it at, and warns when
embeddings dominate.

---

## Two bugs this phase found

### The size measurement was wrong by 600x

The first run reported **0.0 MB for a 17 MB model.**

ONNX keeps large tensors in a separate `.data` file next to the graph, and torch 2.14's
exporter does this for models of any size. The `.onnx` file is 26 KB of structure; every
weight lives in the sidecar. `file_size_mb` was only counting the graph.

In a phase whose entire deliverable is a size table, that error would have produced a
spectacular-looking result that was pure measurement artefact. Fixed, tested, and the
benchmark now flags any model reporting under 0.01 MB as implausible. (D-032)

### The CORAL head could not be quantised

```
bias tensor's element count must equal B's last dimension (1), but got 2
```

Phase 4 chose a CORAL head because its shared weight vector guarantees the model cannot
say P(≥RED) > P(≥YELLOW) — an ordering both the abstention threshold and the escalate-only
override depend on. That design adds one bias per cut point, written as
`projection(pooled) + cut_points`.

Correct PyTorch. But it exports as a MatMul followed by an Add, which onnxruntime's INT8
quantiser recognises as a fused bias — and then fails, because the "bias" has 2 elements
while the MatMul produces 1 column.

Fixed by expanding explicitly before the add: same arithmetic, different graph. A test
asserts the numbers are unchanged, and another runs a quantised CORAL model so this cannot
regress.

**The general lesson:** a Phase 4 modelling decision collided with a Phase 6 deployment
constraint, and it could only be found by actually quantising. Worth having built the edge
pipeline now rather than at the end. (D-031)

---

## What these numbers are, and what they are not

**Measured with random weights.** The MuRIL download (≈900 MB) stalled at zero bytes on
this connection, so the model was built from its config instead.

That is legitimate for this measurement and not for others: an INT8 model occupies the
same bytes and runs the same kernels whether its weights were trained or randomised.
**Size and latency are properties of the architecture. Only accuracy depends on the
weights.** So:

- **Size: real.** 903.7 MB fp32, 226.3 MB INT8, 51.5 MB distilled INT8.
- **Latency: real, but on the wrong hardware** — see below.
- **Accuracy and RED-sensitivity delta: NOT measured.** Reported as em dashes, never as
  blanks or zeros. A test asserts an unmeasured value never renders as `0.0%`, because an
  unmeasured number that looks like a measured bad one is worse than no number.

**The latency caveat matters for the paper.** These timings are from an Apple Silicon Mac,
not a cheap Android phone. A budget handset's CPU could plausibly be 10–50x slower, which
would put MuRIL fp32 near or past the 1-second budget while leaving the distilled INT8
student comfortable. **Phase 8 must re-measure on a real device**; until then, treat the
latency column as a lower bound and the *ordering* between models as the reliable part.

**Parity:** INT8 agreed with fp32 on 100% of test prompts, max absolute logit difference
0.0095. Encouraging, but on random weights and five prompts — this needs redoing on a
trained model with a real evaluation set, where the number that matters is whether
quantisation ever flips a RED.

---

## What was built

| File | What it does |
|---|---|
| `edge/distill.py` | Distillation loss (soft + hard targets), student config, agreement rate. |
| `edge/export.py` | ONNX export with dynamic axes, INT8 quantisation, `OnnxPredictor`. |
| `edge/bench.py` | Size, p50/p95 latency, peak memory, parity, the results table. |
| `scripts/compress.py` | The whole pipeline plus the parameter-budget breakdown. |

`OnnxPredictor` satisfies the same `Predictor` protocol as `TransformerPredictor`, so
`screen()` cannot tell them apart — which is what makes the parity test meaningful and
what lets the Flutter app swap one for the other in Phase 8.

Tests: **410 passed**, lint clean.

---

## How to run it

```bash
make compress                                    # MuRIL architecture, no download needed
uv run python scripts/compress.py --encoder google/bert_uncased_L-2_H-128_A-2
uv run python scripts/compress.py --threads 4 --runs 100
```

Results land in `results/phase6_edge.{md,json}`.

---

## What is still a placeholder or draft

- **No trained model, so no accuracy delta.** This is the missing half of RQ4 and it needs
  Phase 4 run on real data.
- **The student is untrained.** `distillation_loss` is implemented and tested, but
  distillation needs a trained teacher to distil *from*. The student's size and latency are
  real; its accuracy is unknown.
- **Latency is from a Mac, not a phone.** Re-measure in Phase 8.
- **Peak memory reads ~0 MB** — `tracemalloc` cannot see onnxruntime's C++ arenas, which is
  where nearly all of it lives. Labelled in the output; a real figure needs OS-level
  measurement on the device.
- **Static quantisation deferred** until there is a representative calibration set.
  Calibrating on 64 MIMIC demo patients of clinician-written English would bake in the
  wrong activation ranges for Hindi speech. (D-030)
- **Vocabulary pruning not attempted** — probably the biggest remaining win, per the
  finding above.
- **The deterministic rule layer's own footprint is unmeasured.** The model is not the only
  thing that has to fit on the phone: spaCy and medspaCy come with the assertion engine.
  D-014 already flagged dropping medspaCy if it proves too heavy to ship; Phase 8 is where
  that has to be decided.

---

## Next

Phase 7 — backend and CHO dashboard: FastAPI (`/screen`, `/sync`, `/cases`,
`/cases/{id}/override`), SQLite with an append-only audit table, a server-rendered
dashboard listing GREY and escalated cases, and `docker-compose.yml` for API + dashboard +
Ollama.
