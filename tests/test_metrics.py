"""Every metric checked against a hand-worked example.

Each test states the arithmetic in the docstring so the expected number can be
verified by reading, not by trusting. A metric confirmed only against another
library is not confirmed — it just agrees with someone else's choices about
edge cases, which is exactly where these differ.
"""

from __future__ import annotations

import math

import pytest

from gramsaathi.core.labels import Colour
from gramsaathi.eval.metrics import (
    LabelError,
    accuracy,
    confusion_matrix,
    coverage,
    coverage_accuracy_curve,
    evaluate,
    expected_calibration_error,
    macro_f1,
    missed_red_rate,
    over_referral_rate,
    quadratic_weighted_kappa,
    red_abstention_rate,
    red_sensitivity,
    red_sent_home_rate,
    under_triage_rate,
)

G, Y, R, X = Colour.GREEN, Colour.YELLOW, Colour.RED, Colour.GREY

# The running example used by several tests below.
#   truth:  GREEN  GREEN   YELLOW  RED
#   pred:   GREEN  YELLOW  YELLOW  RED
TRUE_4 = [G, G, Y, R]
PRED_4 = [G, Y, Y, R]


# --- RED safety metrics ---------------------------------------------------


def test_red_sensitivity_by_hand() -> None:
    """3 true REDs; 2 predicted RED. Sensitivity = 2/3."""
    y_true = [R, R, R, G]
    y_pred = [R, R, Y, G]
    assert red_sensitivity(y_true, y_pred) == pytest.approx(2 / 3)
    assert missed_red_rate(y_true, y_pred) == pytest.approx(1 / 3)


def test_missed_red_and_sensitivity_always_sum_to_one() -> None:
    y_true = [R, R, R, R, G, Y]
    y_pred = [R, Y, G, R, G, Y]
    assert red_sensitivity(y_true, y_pred) + missed_red_rate(y_true, y_pred) == pytest.approx(1.0)


def test_sent_home_is_a_subset_of_missed() -> None:
    """4 true REDs: 1 correct, 1 called YELLOW, 2 called GREEN.
    missed = 3/4 = 0.75; sent home = 2/4 = 0.5. A RED called YELLOW still
    reaches a doctor; a RED called GREEN is told to stay home."""
    y_true = [R, R, R, R]
    y_pred = [R, Y, G, G]
    assert missed_red_rate(y_true, y_pred) == pytest.approx(0.75)
    assert red_sent_home_rate(y_true, y_pred) == pytest.approx(0.5)
    assert red_sent_home_rate(y_true, y_pred) <= missed_red_rate(y_true, y_pred)


def test_no_reds_in_the_set_gives_nan_not_a_perfect_score() -> None:
    """A split with no RED cases must not report sensitivity 1.0 — that would
    read as perfect safety on evidence that does not exist."""
    assert math.isnan(red_sensitivity([G, Y], [G, Y]))
    assert math.isnan(missed_red_rate([G, Y], [G, Y]))
    assert math.isnan(red_sent_home_rate([G, Y], [G, Y]))


# --- abstention -----------------------------------------------------------


def test_abstention_is_excluded_from_safety_metrics_but_reported() -> None:
    """4 true REDs, 2 abstained. Of the 2 covered, 1 is RED -> sensitivity 1/2.
    The 2 abstentions surface as red_abstention_rate = 2/4."""
    y_true = [R, R, R, R]
    y_pred = [R, Y, X, X]
    assert red_sensitivity(y_true, y_pred) == pytest.approx(0.5)
    assert red_abstention_rate(y_true, y_pred) == pytest.approx(0.5)
    assert coverage(y_pred) == pytest.approx(0.5)


def test_abstaining_on_everything_cannot_buy_a_good_score() -> None:
    """The failure mode the coverage number exists to catch."""
    y_true = [R, R, G, Y]
    y_pred = [X, X, X, X]
    assert coverage(y_pred) == 0.0
    assert math.isnan(red_sensitivity(y_true, y_pred))
    assert red_abstention_rate(y_true, y_pred) == pytest.approx(1.0)


def test_grey_is_rejected_as_ground_truth() -> None:
    with pytest.raises(LabelError, match="never a ground-truth label"):
        red_sensitivity([X], [R])


# --- direction of error ---------------------------------------------------


def test_under_and_over_by_hand() -> None:
    """5 covered cases:
      G->G  exact      Y->G  under     G->R  over
      R->Y  under      Y->Y  exact
    under = 2/5 = 0.4, over = 1/5 = 0.2, accuracy = 2/5 = 0.4."""
    y_true = [G, Y, G, R, Y]
    y_pred = [G, G, R, Y, Y]
    assert under_triage_rate(y_true, y_pred) == pytest.approx(0.4)
    assert over_referral_rate(y_true, y_pred) == pytest.approx(0.2)
    assert accuracy(y_true, y_pred) == pytest.approx(0.4)


def test_the_three_directions_partition_every_covered_case() -> None:
    y_true = [G, Y, R, G, Y, R, G]
    y_pred = [Y, G, R, G, R, Y, R]
    total = (
        under_triage_rate(y_true, y_pred)
        + over_referral_rate(y_true, y_pred)
        + accuracy(y_true, y_pred)
    )
    assert total == pytest.approx(1.0)


def test_a_referral_everything_model_is_safe_and_useless() -> None:
    """Predicting RED for everyone: perfect sensitivity, no under-triage, and an
    over-referral rate that shows why it is worthless."""
    y_true = [G, G, Y, Y, R]
    y_pred = [R, R, R, R, R]
    assert red_sensitivity(y_true, y_pred) == pytest.approx(1.0)
    assert under_triage_rate(y_true, y_pred) == pytest.approx(0.0)
    assert over_referral_rate(y_true, y_pred) == pytest.approx(0.8)


# --- confusion matrix -----------------------------------------------------


def test_confusion_matrix_by_hand() -> None:
    matrix = confusion_matrix(TRUE_4 + [R], PRED_4 + [X])
    assert matrix["GREEN"] == {"GREEN": 1, "YELLOW": 1, "RED": 0, "GREY": 0}
    assert matrix["YELLOW"] == {"GREEN": 0, "YELLOW": 1, "RED": 0, "GREY": 0}
    assert matrix["RED"] == {"GREEN": 0, "YELLOW": 0, "RED": 1, "GREY": 1}
    assert list(matrix) == ["GREEN", "YELLOW", "RED"]  # fixed order, no GREY row


# --- macro F1 -------------------------------------------------------------


def test_macro_f1_by_hand() -> None:
    """On the running example:
    GREEN  tp=1 fp=0 fn=1 -> 2*1/(2+0+1) = 2/3
    YELLOW tp=1 fp=1 fn=0 -> 2*1/(2+1+0) = 2/3
    RED    tp=1 fp=0 fn=0 -> 1
    macro = (2/3 + 2/3 + 1)/3 = 7/9"""
    assert macro_f1(TRUE_4, PRED_4) == pytest.approx(7 / 9)


def test_absent_classes_are_skipped_not_scored_zero() -> None:
    """The MIMIC demo has no GREEN in val or test. Scoring an absent class 0
    would drag the mean down for a reason unrelated to the model."""
    y_true = [Y, Y, R, R]
    y_pred = [Y, Y, R, R]
    assert macro_f1(y_true, y_pred) == pytest.approx(1.0)


# --- quadratic weighted kappa --------------------------------------------


def test_qwk_by_hand() -> None:
    """Worked on the running example, ranks GREEN=0 YELLOW=1 RED=2.

    observed O = [[1,1,0],
                  [0,1,0],
                  [0,0,1]]              n = 4
    weights  w[i][j] = (i-j)^2 / 4
    marginals: true [2,1,1], pred [1,2,1]
    expected E = outer(true,pred)/4 = [[0.5,1,0.5],
                                       [0.25,0.5,0.25],
                                       [0.25,0.5,0.25]]
    sum(w*O) = 0.25*1 = 0.25
    sum(w*E) = 0.25 + 0.5 + 0.0625 + 0.0625 + 0.25 + 0.125 = 1.25
    kappa = 1 - 0.25/1.25 = 0.8"""
    assert quadratic_weighted_kappa(TRUE_4, PRED_4) == pytest.approx(0.8)


def test_qwk_matches_sklearn_as_a_cross_check() -> None:
    """Independent confirmation of the hand arithmetic above."""
    from sklearn.metrics import cohen_kappa_score

    from gramsaathi.core.labels import rank

    y_true = [G, G, Y, R, R, Y, G, R]
    y_pred = [G, Y, Y, R, Y, Y, R, R]
    expected = cohen_kappa_score(
        [rank(c) for c in y_true], [rank(c) for c in y_pred], weights="quadratic", labels=[0, 1, 2]
    )
    assert quadratic_weighted_kappa(y_true, y_pred) == pytest.approx(expected)


def test_qwk_is_one_for_perfect_agreement() -> None:
    y = [G, Y, R, G, Y, R]
    assert quadratic_weighted_kappa(y, y) == pytest.approx(1.0)


def test_qwk_penalises_a_bigger_ordinal_gap_more() -> None:
    """GREEN called RED must cost more than GREEN called YELLOW."""
    y_true = [G, G, Y, R]
    near = quadratic_weighted_kappa(y_true, [Y, G, Y, R])
    far = quadratic_weighted_kappa(y_true, [R, G, Y, R])
    assert far < near


# --- calibration ----------------------------------------------------------


def test_ece_by_hand() -> None:
    """4 predictions all at confidence 0.9, of which 2 are correct.
    One bin: accuracy 0.5, mean confidence 0.9, gap 0.4, weight 1 -> ECE = 0.4."""
    assert expected_calibration_error([True, True, False, False], [0.9, 0.9, 0.9, 0.9]) == (
        pytest.approx(0.4)
    )


def test_ece_is_zero_when_confidence_matches_reality() -> None:
    """10 cases at 0.9 confidence, 9 correct — exactly as promised."""
    correct = [True] * 9 + [False]
    assert expected_calibration_error(correct, [0.9] * 10) == pytest.approx(0.0)


def test_ece_rejects_out_of_range_confidence() -> None:
    with pytest.raises(LabelError, match=r"\[0, 1\]"):
        expected_calibration_error([True], [1.4])


def test_confidence_of_exactly_one_is_binned() -> None:
    """The last bin must be closed on the right, or perfect confidence vanishes."""
    assert expected_calibration_error([False], [1.0]) == pytest.approx(1.0)


# --- coverage-accuracy curve ---------------------------------------------


def test_curve_improves_when_confidence_is_informative() -> None:
    """Confidence ordered so the wrong answers are the least confident: dropping
    them must raise accuracy. This is the evidence that justifies a GREY
    threshold at all."""
    y_true = [R, R, G, G]
    y_pred = [R, R, Y, Y]  # the two GREENs are wrong
    confidence = [0.9, 0.8, 0.2, 0.1]

    curve = coverage_accuracy_curve(y_true, y_pred, confidence, steps=3)
    assert curve[0].coverage == pytest.approx(1.0)
    assert curve[0].accuracy == pytest.approx(0.5)
    assert curve[-1].accuracy > curve[0].accuracy


def test_curve_stays_flat_when_confidence_is_noise() -> None:
    """A model whose confidence means nothing gains nothing from abstaining."""
    y_true = [R, G, R, G]
    y_pred = [R, G, Y, Y]
    curve = coverage_accuracy_curve(y_true, y_pred, [0.5] * 4, steps=3)
    assert curve[0].accuracy == pytest.approx(0.5)


def test_curve_reports_red_sensitivity_alongside_accuracy() -> None:
    """Accuracy and safety can move in opposite directions as coverage falls;
    only one of them is a safety property."""
    curve = coverage_accuracy_curve([R, R, G], [R, Y, G], [0.9, 0.1, 0.8], steps=2)
    assert all(hasattr(point, "red_sensitivity") for point in curve)
    assert curve[0].n_kept == 3


# --- the full report ------------------------------------------------------


def test_evaluate_assembles_everything() -> None:
    report = evaluate(TRUE_4 + [R], PRED_4 + [X], confidence=[0.9, 0.3, 0.8, 0.95, 0.2])

    assert report.n == 5
    assert report.n_covered == 4
    assert report.coverage == pytest.approx(0.8)
    assert report.support == {"GREEN": 2, "YELLOW": 1, "RED": 2}
    assert report.red_abstention_rate == pytest.approx(0.5)
    assert report.macro_f1 == pytest.approx(7 / 9)
    assert report.expected_calibration_error is not None


def test_scalar_metrics_are_all_floats_for_mlflow() -> None:
    report = evaluate(TRUE_4, PRED_4)
    scalars = report.scalar_metrics()
    assert all(isinstance(v, float) for v in scalars.values())
    assert "confusion" not in scalars and "support" not in scalars


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(LabelError, match="length mismatch"):
        evaluate([R, G], [R])


def test_empty_input_is_rejected() -> None:
    with pytest.raises(LabelError, match="no records"):
        evaluate([], [])
