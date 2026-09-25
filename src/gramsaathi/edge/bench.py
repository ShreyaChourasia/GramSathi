"""Measure what compression actually bought: size, latency, memory, agreement.

RQ4 asks what is lost by compressing the core to run offline on a cheap phone,
and "lost" has two halves that must be reported together:

* **What we gained** — megabytes and milliseconds. These depend only on the
  architecture, so they are measurable without a trained model and are honest
  numbers today.
* **What we gave up** — accuracy, and specifically RED sensitivity. This needs a
  trained model. Where there is none, the benchmark reports NaN rather than a
  flattering blank.

p50 and p95 are both reported because a triage aid is used once per patient, not
in a batch: the worker experiences the *tail*, and a median of 300 ms with a p95
of 3 s is a bad experience however good the average looks.
"""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# Build-plan targets for a cheap phone.
TARGET_SIZE_MB = 150.0
TARGET_LATENCY_SECONDS = 1.0


@dataclass
class BenchmarkResult:
    """One model, measured."""

    name: str
    size_mb: float
    p50_ms: float
    p95_ms: float
    mean_ms: float
    peak_memory_mb: float
    runs: int
    threads: int = 1
    batch_size: int = 1
    accuracy: float = float("nan")
    red_sensitivity: float = float("nan")
    agreement_with_reference: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def meets_size_target(self) -> bool:
        return self.size_mb <= TARGET_SIZE_MB

    @property
    def meets_latency_target(self) -> bool:
        return self.p95_ms <= TARGET_LATENCY_SECONDS * 1000

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "meets_size_target": self.meets_size_target,
            "meets_latency_target": self.meets_latency_target,
        }


def measure_latency(
    predictor: Any,
    prompts: list[str],
    runs: int = 30,
    warmup: int = 3,
) -> tuple[float, float, float]:
    """Return (p50, p95, mean) milliseconds per single prediction.

    The warm-up runs are discarded. The first call to an ONNX session allocates
    arenas and resolves kernels, so including it would report a startup cost as
    if it were the per-patient cost — flattering to whichever model happened to
    be measured second.
    """
    for _ in range(warmup):
        predictor.predict_logits(prompts[:1])

    timings: list[float] = []
    for index in range(runs):
        prompt = prompts[index % len(prompts)]
        start = time.perf_counter()
        predictor.predict_logits([prompt])
        timings.append((time.perf_counter() - start) * 1000)

    timings.sort()
    p95_index = max(0, min(len(timings) - 1, int(round(0.95 * (len(timings) - 1)))))
    return statistics.median(timings), timings[p95_index], statistics.fmean(timings)


def measure_peak_memory(predictor: Any, prompts: list[str]) -> float:
    """Peak Python-side allocation during one prediction, in MB.

    A floor, not the real figure: `tracemalloc` cannot see memory allocated
    inside onnxruntime's C++ arenas, which is most of it. Reported anyway
    because the *relative* comparison between models is still informative, and
    labelled so nobody quotes it as the phone's true requirement.
    """
    gc.collect()
    tracemalloc.start()
    predictor.predict_logits(prompts[:1])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


def benchmark(
    name: str,
    predictor: Any,
    prompts: list[str],
    size_mb: float,
    runs: int = 30,
    threads: int = 1,
    reference_logits: np.ndarray | None = None,
) -> BenchmarkResult:
    """Measure one model end to end."""
    p50, p95, mean = measure_latency(predictor, prompts, runs=runs)
    peak = measure_peak_memory(predictor, prompts)

    agreement = float("nan")
    notes: list[str] = ["peak memory is Python-side only; the runtime's own arenas are not counted"]

    if size_mb <= 0.01:
        notes.append("size looks implausibly small — check for uncounted external-data files")

    if reference_logits is not None:
        logits = np.asarray(predictor.predict_logits(prompts))
        agreement = float(
            (logits.argmax(axis=1) == np.asarray(reference_logits).argmax(axis=1)).mean()
        )

    return BenchmarkResult(
        name=name,
        size_mb=size_mb,
        p50_ms=p50,
        p95_ms=p95,
        mean_ms=mean,
        peak_memory_mb=peak,
        runs=runs,
        threads=threads,
        agreement_with_reference=agreement,
        notes=notes,
    )


def parity(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float, int]:
    """Compare two models' outputs: (agreement, max absolute logit gap, n disagreeing).

    Agreement on the predicted *class* is the number that matters for deployment.
    A model can match the reference's aggregate accuracy while disagreeing on
    many individual patients, and it is the per-case behaviour a clinician
    signed off on.

    The max logit gap is reported alongside, because near-identical logits that
    happen to straddle a decision boundary are a different problem from a model
    that has genuinely drifted.
    """
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {candidate.shape}")

    same = reference.argmax(axis=1) == candidate.argmax(axis=1)
    return (
        float(same.mean()),
        float(np.abs(reference - candidate).max()),
        int((~same).sum()),
    )


def markdown_table(results: list[BenchmarkResult]) -> str:
    """The Phase 6 results table."""
    header = (
        "| Model | Size (MB) | p50 (ms) | p95 (ms) | Peak mem (MB) | "
        "Agreement | Size OK | Latency OK |"
    )
    divider = "|" + "|".join(["---"] * 8) + "|"

    def pct(value: float) -> str:
        """NaN renders as an em dash — an unmeasured number must not look like 0."""
        return "—" if value != value else f"{value:.1%}"

    rows = [
        f"| {r.name} | {r.size_mb:.1f} | {r.p50_ms:.1f} | {r.p95_ms:.1f} | "
        f"{r.peak_memory_mb:.1f} | {pct(r.agreement_with_reference)} | "
        f"{'yes' if r.meets_size_target else 'NO'} | "
        f"{'yes' if r.meets_latency_target else 'NO'} |"
        for r in results
    ]
    return "\n".join([header, divider, *rows])
