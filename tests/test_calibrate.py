"""Calibration and abstention. Hard Rule 8 lives here."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gramsaathi.core.calibrate import (
    Calibration,
    apply_temperature,
    fit_grey_threshold,
    fit_on_validation,
    fit_temperature,
    negative_log_likelihood,
    red_sensitivity_at_threshold,
    softmax,
)
from gramsaathi.core.labels import Colour


def confident_logits(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits that are right most of the time but wildly overconfident."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    logits = rng.normal(scale=0.5, size=(n, 3))
    logits[np.arange(n), labels] += 8.0  # absurdly peaked
    wrong = rng.random(n) < 0.25
    logits[wrong] = logits[wrong][:, ::-1]  # break it on a quarter of cases
    return logits, labels


# --- temperature scaling --------------------------------------------------


def test_softmax_rows_sum_to_one() -> None:
    assert softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])).sum(axis=1) == pytest.approx(1.0)


def test_temperature_does_not_change_the_predicted_class() -> None:
    """The key property: calibration adjusts confidence, never accuracy."""
    logits = np.array([[2.0, 1.0, 0.5], [0.1, 3.0, 0.2]])
    base = apply_temperature(logits, 1.0).argmax(axis=1)
    for temperature in (0.2, 0.5, 2.0, 5.0, 10.0):
        assert (apply_temperature(logits, temperature).argmax(axis=1) == base).all()


def test_higher_temperature_softens_confidence() -> None:
    logits = np.array([[5.0, 0.0, 0.0]])
    assert apply_temperature(logits, 5.0).max() < apply_temperature(logits, 1.0).max()


def test_temperature_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        apply_temperature(np.zeros((1, 3)), 0.0)


def test_fitting_reduces_negative_log_likelihood() -> None:
    """An overconfident model should be softened, and measurably improved."""
    logits, labels = confident_logits()
    temperature = fit_temperature(logits, labels)

    before = negative_log_likelihood(apply_temperature(logits, 1.0), labels)
    after = negative_log_likelihood(apply_temperature(logits, temperature), labels)

    assert after <= before
    assert temperature > 1.0, "an overconfident model needs softening"


def test_fitting_rejects_empty_and_mismatched_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        fit_temperature(np.zeros((0, 3)), np.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="logit rows"):
        fit_temperature(np.zeros((5, 3)), np.zeros(3, dtype=int))


# --- the GREY threshold ---------------------------------------------------


def test_threshold_zero_means_never_abstain() -> None:
    probabilities = softmax(np.random.default_rng(1).normal(size=(50, 3)))
    labels = np.random.default_rng(2).integers(0, 3, 50)
    _, coverage = red_sensitivity_at_threshold(probabilities, labels, 0.0)
    assert coverage == 1.0


def test_raising_the_threshold_never_raises_coverage() -> None:
    rng = np.random.default_rng(3)
    probabilities = softmax(rng.normal(size=(200, 3)))
    labels = rng.integers(0, 3, 200)
    coverages = [
        red_sensitivity_at_threshold(probabilities, labels, t)[1] for t in (0.0, 0.4, 0.5, 0.6, 0.9)
    ]
    assert coverages == sorted(coverages, reverse=True)


def test_an_unreachable_target_returns_zero_and_says_so() -> None:
    """Visible failure beats silently returning the best available."""
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(300, 3))  # pure noise: no threshold can help
    labels = rng.integers(0, 3, 300)

    calibration = fit_on_validation(logits, labels, target_red_sensitivity=0.99)
    assert calibration.grey_threshold == 0.0
    assert not calibration.target_met
    assert any("NOT reachable" in note for note in calibration.notes)


def test_abstention_is_capped() -> None:
    """A system that abstains on most cases has stopped being useful."""
    rng = np.random.default_rng(5)
    logits = rng.normal(size=(300, 3))
    labels = rng.integers(0, 3, 300)
    probabilities = softmax(logits)

    threshold = fit_grey_threshold(probabilities, labels, 0.99, max_abstention=0.1)
    _, coverage = red_sensitivity_at_threshold(probabilities, labels, threshold)
    assert 1.0 - coverage <= 0.5


def test_no_reds_in_validation_is_flagged() -> None:
    rng = np.random.default_rng(6)
    logits = rng.normal(size=(120, 3))
    labels = rng.integers(0, 2, 120)  # GREEN and YELLOW only
    calibration = fit_on_validation(logits, labels)
    assert any("no RED cases" in note for note in calibration.notes)


def test_small_validation_sets_are_flagged() -> None:
    """The MIMIC demo has 37 val records — too few to calibrate on."""
    rng = np.random.default_rng(7)
    calibration = fit_on_validation(rng.normal(size=(37, 3)), rng.integers(0, 3, 37))
    assert any("too few" in note for note in calibration.notes)


# --- Hard Rule 8 ----------------------------------------------------------


def test_calibration_records_that_it_was_fitted_on_validation() -> None:
    rng = np.random.default_rng(8)
    calibration = fit_on_validation(rng.normal(size=(150, 3)), rng.integers(0, 3, 150))
    assert calibration.fitted_on == "val"
    assert calibration.n_fitted == 150


def test_fit_on_validation_has_no_parameter_for_test_data() -> None:
    """Hard Rule 8 enforced by the signature, not by remembering.

    There is no argument through which test logits could be passed, so the
    threshold cannot be tuned on test even by accident.
    """
    import inspect

    parameters = set(inspect.signature(fit_on_validation).parameters)
    assert parameters == {
        "val_logits",
        "val_labels",
        "target_red_sensitivity",
        "max_abstention",
    }
    assert not any("test" in p for p in parameters)


# --- decisions ------------------------------------------------------------


def test_decide_returns_grey_below_the_threshold() -> None:
    calibration = Calibration(temperature=1.0, grey_threshold=0.9, target_red_sensitivity=0.95)
    confident = np.array([[10.0, 0.0, 0.0]])
    unsure = np.array([[0.0, 0.0, 0.0]])

    assert calibration.decide(confident)[0][0] is Colour.GREEN
    assert calibration.decide(unsure)[0][0] is Colour.GREY


def test_decide_is_deterministic() -> None:
    calibration = Calibration(temperature=1.3, grey_threshold=0.5, target_red_sensitivity=0.95)
    logits = np.random.default_rng(9).normal(size=(20, 3))
    first = calibration.decide(logits)
    for _ in range(5):
        colours, probabilities = calibration.decide(logits)
        assert colours == first[0]
        assert np.allclose(probabilities, first[1])


def test_target_met_is_false_when_sensitivity_is_nan() -> None:
    calibration = Calibration(
        temperature=1.0,
        grey_threshold=0.0,
        target_red_sensitivity=0.95,
        achieved_red_sensitivity=math.nan,
    )
    assert not calibration.target_met
