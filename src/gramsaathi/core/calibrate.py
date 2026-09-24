"""Turn raw model scores into trustworthy probabilities, and decide when to abstain.

Two jobs, both fitted on **validation data only** (Hard Rule 8):

1. **Temperature scaling.** A neural network's softmax output is usually
   overconfident — it says 0.95 for things it gets right 80% of the time.
   Dividing the logits by a single learned scalar fixes most of that without
   changing which class wins, so accuracy is untouched and only the confidence
   becomes honest. That matters here because the GREY threshold is a cutoff on
   confidence, and a cutoff on a dishonest number does not mean what it says.

2. **The GREY threshold.** Choose the lowest confidence at which the system is
   still allowed to answer, picked to reach a target RED sensitivity. Below it
   the system abstains and a human sees the case.

Both are fitted by `fit_on_validation`, which takes validation arrays and has no
way to see test data. Nothing in this module can be fitted on test — see
`docs/decisions.md` D-021 for why that is enforced by the signature rather than
by remembering.

No torch here on purpose: numpy and scipy only, so the core stays light for
Phase 6's on-phone target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar

from gramsaathi.core.labels import Colour, rank

# Column order for every probability array in the project: GREEN, YELLOW, RED.
PROBABILITY_COLUMNS: tuple[Colour, ...] = (Colour.GREEN, Colour.YELLOW, Colour.RED)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by 1/T and softmax. T > 1 softens, T < 1 sharpens."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return softmax(np.asarray(logits, dtype=float) / temperature)


def negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Mean NLL of the true classes. The objective temperature scaling minimises."""
    clipped = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, bounds: tuple[float, float] = (0.05, 10.0)
) -> float:
    """Find the single scalar that best calibrates these logits.

    One parameter, fitted on validation. It cannot change the ranking of classes
    — only how confident the model sounds — so it cannot improve or damage
    accuracy, which is exactly the property we want from a calibration step.
    """
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(logits) != len(labels):
        raise ValueError(f"{len(logits)} logit rows but {len(labels)} labels")
    if len(labels) == 0:
        raise ValueError("cannot fit a temperature on an empty validation set")

    result = minimize_scalar(
        lambda t: negative_log_likelihood(apply_temperature(logits, t), labels),
        bounds=bounds,
        method="bounded",
    )
    return float(result.x)


# --------------------------------------------------------------------------
# abstention
# --------------------------------------------------------------------------


def _predicted_colours(probabilities: np.ndarray) -> list[Colour]:
    return [PROBABILITY_COLUMNS[int(i)] for i in probabilities.argmax(axis=1)]


def red_sensitivity_at_threshold(
    probabilities: np.ndarray, labels: np.ndarray, threshold: float
) -> tuple[float, float]:
    """(RED sensitivity, coverage) if we abstain below `threshold`.

    Sensitivity is measured on the cases the system still answers, matching how
    `eval/metrics.py` computes it, so the number chosen here is the number
    reported later.
    """
    confidence = probabilities.max(axis=1)
    predicted = _predicted_colours(probabilities)
    covered = confidence >= threshold

    red_index = rank(Colour.RED)
    is_red = np.asarray(labels) == red_index
    answered_reds = is_red & covered

    if not answered_reds.any():
        return float("nan"), float(covered.mean())

    caught = sum(1 for i in np.flatnonzero(answered_reds) if predicted[i] is Colour.RED)
    return caught / int(answered_reds.sum()), float(covered.mean())


def fit_grey_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    target_red_sensitivity: float = 0.95,
    max_abstention: float = 0.5,
) -> float:
    """Lowest threshold reaching the target RED sensitivity on validation.

    Walks candidate thresholds upward and takes the **first** that hits the
    target, because a higher threshold buys sensitivity with coverage and the
    cheapest sufficient one is what we want. `max_abstention` caps the trade:
    a system that abstains on most cases has stopped being useful to an ASHA
    worker, whatever its sensitivity.

    Returns 0.0 when the target is unreachable within the cap — meaning "never
    abstain, because abstaining does not get you there". That is deliberately
    visible rather than silently returning the best available: the caller should
    know the target was not met.
    """
    if not 0.0 <= target_red_sensitivity <= 1.0:
        raise ValueError("target_red_sensitivity must be in [0, 1]")

    confidence = np.sort(np.unique(probabilities.max(axis=1)))
    for threshold in confidence:
        sensitivity, coverage = red_sensitivity_at_threshold(
            probabilities, labels, float(threshold)
        )
        if 1.0 - coverage > max_abstention:
            break
        if not np.isnan(sensitivity) and sensitivity >= target_red_sensitivity:
            return float(threshold)
    return 0.0


@dataclass(frozen=True)
class Calibration:
    """A fitted calibration. Carries where it came from, so it cannot be misread."""

    temperature: float
    grey_threshold: float
    target_red_sensitivity: float
    fitted_on: str = "val"
    n_fitted: int = 0
    achieved_red_sensitivity: float = float("nan")
    achieved_coverage: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def target_met(self) -> bool:
        achieved = self.achieved_red_sensitivity
        return not np.isnan(achieved) and achieved >= self.target_red_sensitivity

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        return apply_temperature(logits, self.temperature)

    def decide(self, logits: np.ndarray) -> tuple[list[Colour], np.ndarray]:
        """Predicted colours (GREY where unsure) and calibrated probabilities."""
        probabilities = self.probabilities(logits)
        confidence = probabilities.max(axis=1)
        colours = [
            colour if confidence[i] >= self.grey_threshold else Colour.GREY
            for i, colour in enumerate(_predicted_colours(probabilities))
        ]
        return colours, probabilities


def fit_on_validation(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    target_red_sensitivity: float = 0.95,
    max_abstention: float = 0.5,
) -> Calibration:
    """Fit temperature and GREY threshold. Validation only, by construction.

    The function takes exactly one set of arrays and labels them `fitted_on:
    "val"`. There is no parameter through which test data could arrive, which
    is how Hard Rule 8 is enforced here — not by a comment asking nicely.
    """
    val_logits = np.asarray(val_logits, dtype=float)
    val_labels = np.asarray(val_labels, dtype=int)

    notes: list[str] = []
    bounds = (0.05, 10.0)
    temperature = fit_temperature(val_logits, val_labels, bounds=bounds)

    # A temperature pinned at a bound means the optimiser wanted to go further.
    # Usually it means the model is wildly overconfident (upper bound) and the
    # calibrated probabilities are still not trustworthy — worth saying out
    # loud rather than reporting a tidy number.
    if temperature >= bounds[1] * 0.999:
        notes.append(
            f"temperature hit the upper bound ({bounds[1]}): the model is more "
            "overconfident than scaling can fix; probabilities remain unreliable"
        )
    elif temperature <= bounds[0] * 1.001:
        notes.append(
            f"temperature hit the lower bound ({bounds[0]}): the model is "
            "underconfident; check for a training problem"
        )
    probabilities = apply_temperature(val_logits, temperature)

    threshold = fit_grey_threshold(
        probabilities, val_labels, target_red_sensitivity, max_abstention
    )
    sensitivity, coverage = red_sensitivity_at_threshold(probabilities, val_labels, threshold)

    if threshold == 0.0:
        notes.append(
            f"target RED sensitivity {target_red_sensitivity:.2f} was NOT reachable "
            f"within max_abstention={max_abstention:.2f}; abstention is disabled"
        )
    if np.isnan(sensitivity):
        notes.append("validation set contains no RED cases; the threshold is unvalidated")
    if len(val_labels) < 100:
        notes.append(
            f"fitted on only {len(val_labels)} validation records — too few to calibrate on"
        )

    return Calibration(
        temperature=temperature,
        grey_threshold=threshold,
        target_red_sensitivity=target_red_sensitivity,
        fitted_on="val",
        n_fitted=len(val_labels),
        achieved_red_sensitivity=sensitivity,
        achieved_coverage=coverage,
        notes=notes,
    )
