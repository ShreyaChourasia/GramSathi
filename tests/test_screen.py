"""`screen()` end to end: determinism, the ablation switch, and the safety order."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gramsaathi.core.calibrate import Calibration
from gramsaathi.core.labels import Colour
from gramsaathi.core.screen import Predictor, ScreeningResult, screen
from gramsaathi.data.schema import PatientRecord, Vitals
from gramsaathi.model.encoder import StubPredictor

NEVER_ABSTAIN = Calibration(
    temperature=1.0,
    grey_threshold=0.0,
    target_red_sensitivity=0.95,
    n_fitted=200,
    achieved_red_sensitivity=0.96,
    achieved_coverage=1.0,
)
ALWAYS_ABSTAIN = Calibration(
    temperature=1.0,
    grey_threshold=0.99,
    target_red_sensitivity=0.95,
    n_fitted=200,
    achieved_red_sensitivity=0.96,
    achieved_coverage=0.5,
)

WORKED_EXAMPLE = "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai"


class FixedPredictor:
    """Always returns the same logits — lets a test pin the model's opinion."""

    def __init__(self, logits: tuple[float, float, float]) -> None:
        self.logits = np.asarray([logits], dtype=float)

    def predict_logits(self, prompts: list[str]) -> np.ndarray:
        return np.repeat(self.logits, len(prompts), axis=0)


class FlatPredictor:
    """Maximally unsure: equal probability on all three."""

    def predict_logits(self, prompts: list[str]) -> np.ndarray:
        return np.zeros((len(prompts), 3))


def record(text: str, **kw) -> PatientRecord:
    base = {
        "record_id": "r1",
        "patient_id": "p1",
        "source_dataset": "test",
        "free_text": text,
    }
    return PatientRecord(**{**base, **kw})


# --- the protocol ---------------------------------------------------------


def test_stub_and_fixed_predictors_satisfy_the_protocol() -> None:
    assert isinstance(StubPredictor(), Predictor)
    assert isinstance(FixedPredictor((0.0, 0.0, 0.0)), Predictor)


def test_a_predictor_returning_the_wrong_shape_is_rejected() -> None:
    class Broken:
        def predict_logits(self, prompts: list[str]) -> np.ndarray:
            return np.zeros((1, 5))

    with pytest.raises(ValueError, match="expected"):
        screen(record("bukhar hai"), Broken(), NEVER_ABSTAIN)


# --- determinism ----------------------------------------------------------


def test_the_same_record_always_gives_the_same_result() -> None:
    """Hard Rule 1: same input, same output, always."""
    rec = record(WORKED_EXAMPLE, age_years=58, narrator_relation="father")
    predictor = StubPredictor(seed=7)

    first = screen(rec, predictor, NEVER_ABSTAIN)
    for _ in range(10):
        again = screen(rec, predictor, NEVER_ABSTAIN)
        assert again.level == first.level
        assert again.prompt == first.prompt
        assert again.probabilities == first.probabilities
        assert again.matched_rules == first.matched_rules
        assert again.reason == first.reason


# --- the RQ1/RQ2 ablation switch -----------------------------------------


def test_the_three_knowledge_arms_differ_only_in_what_is_appended() -> None:
    rec = record(
        "seene mein dard hai aur saans phool rahi hai",
        age_years=58,
        vitals=Vitals(heart_rate=110, spo2=88),
    )
    predictor = StubPredictor(seed=1)

    none = screen(rec, predictor, NEVER_ABSTAIN, knowledge_source="none")
    vitals = screen(rec, predictor, NEVER_ABSTAIN, knowledge_source="vitals")
    danger = screen(rec, predictor, NEVER_ABSTAIN, knowledge_source="danger_signs")

    assert "Vital signs" not in none.prompt
    assert "Clinical guidance" not in none.prompt

    assert "heart rate 110" in vitals.prompt
    assert "Clinical guidance" not in vitals.prompt

    assert "Clinical guidance" in danger.prompt
    assert "Vital signs" not in danger.prompt
    assert none.prompt in danger.prompt, "danger_signs must be `none` plus guidance"


def test_rules_are_matched_in_every_arm_even_when_unused() -> None:
    """The evidence is always collected, so an audit log is complete whichever
    arm produced the number."""
    rec = record("saanp ne kaata hai", age_years=35)
    for arm in ("none", "vitals", "danger_signs"):
        result = screen(rec, StubPredictor(), NEVER_ABSTAIN, knowledge_source=arm)
        assert "DS-030" in result.matched_rules


def test_the_village_case_makes_the_vitals_arm_a_no_op() -> None:
    rec = record("seene mein dard hai", age_years=58)  # no instruments
    none = screen(rec, StubPredictor(), NEVER_ABSTAIN, knowledge_source="none")
    vitals = screen(rec, StubPredictor(), NEVER_ABSTAIN, knowledge_source="vitals")
    assert none.prompt == vitals.prompt


# --- the override, and its place in the order -----------------------------


def test_a_danger_sign_escalates_a_confident_green() -> None:
    green = FixedPredictor((10.0, 0.0, 0.0))
    result = screen(record("saanp ne kaata hai", age_years=35), green, NEVER_ABSTAIN)
    assert result.model_level is Colour.GREEN
    assert result.level is Colour.RED
    assert result.override.applied


def test_a_danger_sign_rescues_an_abstention() -> None:
    """Uncertainty must never be able to bury a danger sign.

    This is why the override runs *after* abstention: a GREY that a RED rule
    matched becomes RED.
    """
    result = screen(record("saanp ne kaata hai", age_years=35), FlatPredictor(), ALWAYS_ABSTAIN)
    assert result.model_level is Colour.GREY
    assert result.level is Colour.RED
    assert not result.abstained
    assert any("forced RED" in note for note in result.notes)


def test_abstention_survives_when_no_rule_matches() -> None:
    result = screen(record("halka sa sar dard hai", age_years=35), FlatPredictor(), ALWAYS_ABSTAIN)
    assert result.level is Colour.GREY
    assert result.abstained


def test_a_denied_symptom_cannot_escalate() -> None:
    """The assertion gate, reaching all the way through screen()."""
    green = FixedPredictor((10.0, 0.0, 0.0))
    denied = screen(record("saanp ne nahi kaata", age_years=35), green, NEVER_ABSTAIN)
    assert denied.matched_rules == ()
    assert denied.level is Colour.GREEN
    assert "snakebite" in denied.denied_concepts


@given(
    logits=st.tuples(st.floats(-8, 8), st.floats(-8, 8), st.floats(-8, 8)),
    text=st.sampled_from(
        [
            "saanp ne kaata hai",
            "bukhar hai",
            "halka sa sar dard",
            "seene mein dard hai aur saans phool rahi hai",
            "khoon beh raha hai",
        ]
    ),
)
@settings(max_examples=100, deadline=None)
def test_property_the_override_never_lowers_the_model_level(
    logits: tuple[float, float, float], text: str
) -> None:
    """Hard Rule 3, as a property over the whole screen() path."""
    order = ["GREEN", "YELLOW", "RED"]
    result = screen(record(text, age_years=40), FixedPredictor(logits), NEVER_ABSTAIN)
    assert order.index(result.level.value) >= order.index(result.model_level.value)


# --- evidence and explanation --------------------------------------------


def test_the_result_separates_denied_from_never_mentioned() -> None:
    """ "they said there is no fever" and "fever never came up" are different
    clinical pictures, and a reviewer must be able to tell them apart."""
    result = screen(record("bukhar nahi hai", age_years=30), StubPredictor(), NEVER_ABSTAIN)
    assert "fever" in result.denied_concepts
    assert "fever" not in result.asserted_concepts


def test_the_reason_names_no_diagnosis_and_no_treatment() -> None:
    """Hard Rule 10, checked crudely on the user-facing sentence."""
    for text in ("saanp ne kaata hai", "seene mein dard hai aur saans phool rahi hai"):
        reason = screen(record(text, age_years=50), StubPredictor(), NEVER_ABSTAIN).reason.lower()
        for banned in ("diagnos", "you have", "give ", "tablet", "mg", "dose"):
            assert banned not in reason


def test_the_worked_example_screens_red() -> None:
    result = screen(
        record(WORKED_EXAMPLE, age_years=58, narrator_relation="father"),
        FixedPredictor((10.0, 0.0, 0.0)),  # model says GREEN
        NEVER_ABSTAIN,
    )
    assert result.asserted_concepts == ("chest_pain", "breathlessness")
    assert result.denied_concepts == ("fever",)
    assert "DS-020" in result.matched_rules
    assert result.level is Colour.RED
    assert isinstance(result, ScreeningResult)


def test_narrator_relation_reaches_the_assertion_engine() -> None:
    """Without it, "Papa ke..." is read as someone else's symptom and discarded."""
    as_father = screen(
        record(WORKED_EXAMPLE, age_years=58, narrator_relation="father"),
        StubPredictor(),
        NEVER_ABSTAIN,
    )
    as_self = screen(
        record(WORKED_EXAMPLE, age_years=58, narrator_relation="self"),
        StubPredictor(),
        NEVER_ABSTAIN,
    )
    assert as_father.asserted_concepts
    assert not as_self.asserted_concepts


def test_probabilities_are_labelled_and_sum_to_one() -> None:
    result = screen(record("bukhar hai"), StubPredictor(), NEVER_ABSTAIN)
    assert set(result.probabilities) == {"GREEN", "YELLOW", "RED"}
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
