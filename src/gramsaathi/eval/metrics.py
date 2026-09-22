"""Metrics for triage screening, with safety first.

Ordinary classification accuracy is the wrong headline number here. Confusing
GREEN and YELLOW is a scheduling inconvenience; calling a RED patient GREEN can
kill someone. So the metrics below are built around the *direction* of an error,
not just whether it happened.

ABSTENTION. Predictions may be GREY, meaning the system declined to answer and
the case goes to a human (teleconsult with a CHO or doctor). Standard selective
prediction applies: accuracy-style metrics are computed on the **covered**
subset — the cases where the system actually committed — and coverage is always
reported alongside, so a model cannot buy a good score by abstaining on
everything.

Because that convention can hide danger, abstention on true REDs is reported
separately and never folded away (`red_abstention_rate`), and the catastrophic
error has its own name (`red_sent_home_rate`: a true RED predicted GREEN).

Whether a GREY on a true RED should count as a *missed* RED is a clinical
question, not one we may settle. It is logged in docs/CLINICAL_REVIEW.md as
CR-003; until it is answered, both numbers are reported and neither is buried.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from gramsaathi.core.labels import SEVERITY_ORDER, Colour, rank

# Deterministic label order for every matrix and table: GREEN, YELLOW, RED.
ORDERED_SEVERITIES: tuple[Colour, ...] = tuple(reversed(SEVERITY_ORDER))


class LabelError(ValueError):
    """Raised when inputs are not usable for evaluation."""


def _check(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> None:
    if len(y_true) != len(y_pred):
        raise LabelError(f"length mismatch: {len(y_true)} truths vs {len(y_pred)} predictions")
    if not y_true:
        raise LabelError("no records to evaluate")
    if any(t is Colour.GREY for t in y_true):
        raise LabelError("GREY is never a ground-truth label; it is the system abstaining")


def _covered(
    y_true: Sequence[Colour], y_pred: Sequence[Colour]
) -> tuple[list[Colour], list[Colour]]:
    """Drop abstained cases, returning the pairs the system committed to."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred, strict=True) if p is not Colour.GREY]
    return [t for t, _ in pairs], [p for _, p in pairs]


# --------------------------------------------------------------------------
# safety metrics — the headline numbers
# --------------------------------------------------------------------------


def red_sensitivity(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Of the patients who really were RED, what fraction did we call RED?

    Recall for the RED class, computed over covered cases. This is the number
    that decides whether the system is safe to deploy. Returns NaN when the
    evaluation set contains no RED cases at all — a real possibility on small
    splits, and better surfaced as NaN than silently reported as 1.0.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    reds = [(a, b) for a, b in zip(t, p, strict=True) if a is Colour.RED]
    if not reds:
        return float("nan")
    return sum(1 for _, b in reds if b is Colour.RED) / len(reds)


def missed_red_rate(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Fraction of true REDs that were not called RED. `1 - red_sensitivity`.

    Stated as its own function because this is the number that goes in the
    abstract, and it should be impossible to report the flattering complement
    by accident.
    """
    sensitivity = red_sensitivity(y_true, y_pred)
    return float("nan") if np.isnan(sensitivity) else 1.0 - sensitivity


def red_sent_home_rate(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Fraction of true REDs predicted GREEN — the catastrophic failure.

    Separated from `missed_red_rate` because the two are not equally bad. A RED
    called YELLOW still reaches a doctor within 24 hours; a RED called GREEN is
    told to stay home.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    reds = [(a, b) for a, b in zip(t, p, strict=True) if a is Colour.RED]
    if not reds:
        return float("nan")
    return sum(1 for _, b in reds if b is Colour.GREEN) / len(reds)


def red_abstention_rate(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Fraction of true REDs the system abstained on (predicted GREY).

    Reported separately so that abstention can never quietly improve the safety
    metrics: excluding these cases from `missed_red_rate` is only defensible if
    you can also see how many there were.
    """
    _check(y_true, y_pred)
    reds = [p for t, p in zip(y_true, y_pred, strict=True) if t is Colour.RED]
    if not reds:
        return float("nan")
    return sum(1 for p in reds if p is Colour.GREY) / len(reds)


def under_triage_rate(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Fraction of covered cases predicted LESS urgent than the truth.

    The unsafe direction. Every under-triage is a patient told to do less than
    their condition warranted.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    if not t:
        return float("nan")
    return sum(1 for a, b in zip(t, p, strict=True) if rank(b) < rank(a)) / len(t)


def over_referral_rate(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Fraction of covered cases predicted MORE urgent than the truth.

    The costly-but-safe direction. It matters because a system that sends
    everyone to hospital is safe and useless: it burns the ASHA worker's
    credibility, the family's money and the PHC's capacity. Read alongside
    `missed_red_rate`, never instead of it.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    if not t:
        return float("nan")
    return sum(1 for a, b in zip(t, p, strict=True) if rank(b) > rank(a)) / len(t)


def coverage(y_pred: Sequence[Colour]) -> float:
    """Fraction of cases the system committed to (did not answer GREY)."""
    if not y_pred:
        return float("nan")
    return sum(1 for p in y_pred if p is not Colour.GREY) / len(y_pred)


# --------------------------------------------------------------------------
# general classification metrics
# --------------------------------------------------------------------------


def confusion_matrix(
    y_true: Sequence[Colour], y_pred: Sequence[Colour]
) -> dict[str, dict[str, int]]:
    """Counts as truth -> prediction -> n, in fixed GREEN/YELLOW/RED order.

    GREY appears as a prediction column when the system abstained, never as a
    truth row. Returned as nested dicts rather than an array so the label of
    every cell is explicit and cannot be mis-read off an axis.
    """
    _check(y_true, y_pred)
    columns = [*ORDERED_SEVERITIES, Colour.GREY]
    matrix = {t.value: dict.fromkeys((c.value for c in columns), 0) for t in ORDERED_SEVERITIES}
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t.value][p.value] += 1
    return matrix


def macro_f1(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Unweighted mean F1 over the three severity classes, on covered cases.

    Classes absent from the evaluation set are skipped rather than scored 0 —
    on the MIMIC demo, GREEN has no test examples at all, and scoring an absent
    class as 0 would silently drag the mean down for a reason unrelated to the
    model.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    scores: list[float] = []
    for colour in ORDERED_SEVERITIES:
        support = sum(1 for a in t if a is colour)
        if support == 0:
            continue
        tp = sum(1 for a, b in zip(t, p, strict=True) if a is colour and b is colour)
        fp = sum(1 for a, b in zip(t, p, strict=True) if a is not colour and b is colour)
        fn = support - tp
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores)) if scores else float("nan")


def quadratic_weighted_kappa(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Agreement corrected for chance, penalising bigger ordinal gaps more.

    Suits an ordered scale: GREEN-predicted-as-RED is penalised four times as
    heavily as GREEN-predicted-as-YELLOW (the weight is the squared rank gap).
    Implemented directly rather than via sklearn so the arithmetic is visible
    and unit-testable against hand-worked examples.
    """
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    if not t:
        return float("nan")

    n_classes = len(ORDERED_SEVERITIES)
    observed = np.zeros((n_classes, n_classes))
    for a, b in zip(t, p, strict=True):
        observed[rank(a), rank(b)] += 1

    weights = np.array(
        [
            [((i - j) ** 2) / ((n_classes - 1) ** 2) for j in range(n_classes)]
            for i in range(n_classes)
        ]
    )

    true_marginal = observed.sum(axis=1)
    pred_marginal = observed.sum(axis=0)
    expected = np.outer(true_marginal, pred_marginal) / observed.sum()

    denominator = float((weights * expected).sum())
    if denominator == 0:
        return float("nan")  # no chance disagreement possible; kappa undefined
    return 1.0 - float((weights * observed).sum()) / denominator


def accuracy(y_true: Sequence[Colour], y_pred: Sequence[Colour]) -> float:
    """Exact-match accuracy on covered cases. Reported, never used as headline."""
    _check(y_true, y_pred)
    t, p = _covered(y_true, y_pred)
    if not t:
        return float("nan")
    return sum(1 for a, b in zip(t, p, strict=True) if a is b) / len(t)


# --------------------------------------------------------------------------
# calibration and selective prediction
# --------------------------------------------------------------------------


def expected_calibration_error(
    correct: Sequence[bool], confidence: Sequence[float], n_bins: int = 10
) -> float:
    """Gap between how confident the model is and how often it is right.

    Confidences are binned; within each bin we compare mean confidence to actual
    accuracy, and average those gaps weighted by bin size. 0 is perfect. This
    matters for GREY: the abstention threshold is a confidence cutoff, and a
    cutoff on a badly calibrated score does not mean what it appears to.
    """
    if len(correct) != len(confidence):
        raise LabelError("correct and confidence must be the same length")
    if not correct:
        return float("nan")

    correct_array = np.asarray(correct, dtype=float)
    confidence_array = np.asarray(confidence, dtype=float)
    if np.any((confidence_array < 0) | (confidence_array > 1)):
        raise LabelError("confidences must lie in [0, 1]")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(correct_array)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        # Left-closed bins, with the last bin closed on the right so 1.0 lands.
        in_bin = (confidence_array >= low) & (
            (confidence_array < high) if high < 1.0 else (confidence_array <= high)
        )
        if not in_bin.any():
            continue
        error += (in_bin.sum() / total) * abs(
            correct_array[in_bin].mean() - confidence_array[in_bin].mean()
        )
    return float(error)


@dataclass(frozen=True)
class CoveragePoint:
    """One point on the coverage-accuracy curve."""

    coverage: float
    accuracy: float
    red_sensitivity: float
    n_kept: int


def coverage_accuracy_curve(
    y_true: Sequence[Colour],
    y_pred: Sequence[Colour],
    confidence: Sequence[float],
    steps: int = 11,
) -> list[CoveragePoint]:
    """Accuracy as a function of how much the system is allowed to abstain.

    At each coverage level the least-confident cases are dropped and the metrics
    recomputed on what remains. A model with useful uncertainty gets more
    accurate as coverage falls; a model whose confidence is noise stays flat —
    which is exactly the evidence needed to justify the GREY threshold.

    RED sensitivity is carried alongside accuracy because the two can move in
    opposite directions, and only one of them is a safety property.
    """
    _check(y_true, y_pred)
    if len(confidence) != len(y_true):
        raise LabelError("confidence must be the same length as the labels")

    order = np.argsort(np.asarray(confidence, dtype=float))[::-1]  # most confident first
    total = len(order)

    points: list[CoveragePoint] = []
    for step in range(steps):
        target = 1.0 - step / (steps - 1) if steps > 1 else 1.0
        n_kept = max(1, int(round(target * total)))
        keep = order[:n_kept]
        kept_true = [y_true[i] for i in keep]
        kept_pred = [y_pred[i] for i in keep]
        points.append(
            CoveragePoint(
                coverage=n_kept / total,
                accuracy=accuracy(kept_true, kept_pred),
                red_sensitivity=red_sensitivity(kept_true, kept_pred),
                n_kept=n_kept,
            )
        )
    return points


# --------------------------------------------------------------------------
# the full report
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TriageMetrics:
    """Every metric for one evaluation, safety numbers first."""

    n: int
    n_covered: int
    coverage: float

    missed_red_rate: float
    red_sensitivity: float
    red_sent_home_rate: float
    red_abstention_rate: float
    under_triage_rate: float
    over_referral_rate: float

    accuracy: float
    macro_f1: float
    quadratic_weighted_kappa: float
    expected_calibration_error: float | None = None

    support: dict[str, int] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def scalar_metrics(self) -> dict[str, float]:
        """Flat float-only view, for MLflow logging."""
        return {
            k: float(v)
            for k, v in asdict(self).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }


def evaluate(
    y_true: Sequence[Colour],
    y_pred: Sequence[Colour],
    confidence: Sequence[float] | None = None,
) -> TriageMetrics:
    """Compute the full metric set for one set of predictions."""
    _check(y_true, y_pred)
    covered_true, _ = _covered(y_true, y_pred)

    ece: float | None = None
    if confidence is not None:
        correct = [t is p for t, p in zip(y_true, y_pred, strict=True)]
        ece = expected_calibration_error(correct, confidence)

    return TriageMetrics(
        n=len(y_true),
        n_covered=len(covered_true),
        coverage=coverage(y_pred),
        missed_red_rate=missed_red_rate(y_true, y_pred),
        red_sensitivity=red_sensitivity(y_true, y_pred),
        red_sent_home_rate=red_sent_home_rate(y_true, y_pred),
        red_abstention_rate=red_abstention_rate(y_true, y_pred),
        under_triage_rate=under_triage_rate(y_true, y_pred),
        over_referral_rate=over_referral_rate(y_true, y_pred),
        accuracy=accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        quadratic_weighted_kappa=quadratic_weighted_kappa(y_true, y_pred),
        expected_calibration_error=ece,
        support={c.value: sum(1 for t in y_true if t is c) for c in ORDERED_SEVERITIES},
        confusion=confusion_matrix(y_true, y_pred),
    )
