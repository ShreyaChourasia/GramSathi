"""Baselines: correct behaviour, and the traps they are designed to expose."""

from __future__ import annotations

import pytest

from gramsaathi.core.labels import Colour
from gramsaathi.data.schema import PatientRecord, Vitals
from gramsaathi.eval.baselines import (
    MajorityClassBaseline,
    TfidfLogisticBaseline,
    build_baseline,
    colours_of,
    labelled_only,
)
from gramsaathi.eval.metrics import missed_red_rate, over_referral_rate

G, Y, R = Colour.GREEN, Colour.YELLOW, Colour.RED


def rec(n: int, text: str, colour: Colour | None, **kw) -> PatientRecord:
    return PatientRecord(
        record_id=f"r{n}",
        patient_id=f"p{n}",
        source_dataset="test",
        free_text=text,
        colour=colour,
        **kw,
    )


def training_set() -> list[PatientRecord]:
    """Separable by wording, deliberately skewed toward RED like the demo."""
    reds = [rec(i, "crushing chest pain and breathlessness", R) for i in range(12)]
    yellows = [rec(100 + i, "persistent fever and cough for three days", Y) for i in range(6)]
    greens = [rec(200 + i, "mild sore throat no other symptoms", G) for i in range(4)]
    return reds + yellows + greens


# --- unlabelled filtering -------------------------------------------------


def test_unlabelled_records_are_dropped() -> None:
    """The MIMIC demo has 15 of these; they must never reach a model."""
    records = [rec(1, "a", R), rec(2, "b", None), rec(3, "c", G)]
    assert len(labelled_only(records)) == 2


def test_unlabelled_reaching_the_model_is_an_error_not_a_silent_skip() -> None:
    with pytest.raises(ValueError, match="unlabelled records reached"):
        colours_of([rec(1, "a", R), rec(2, "b", None)])


# --- majority baseline ----------------------------------------------------


def test_majority_predicts_the_most_common_training_colour() -> None:
    model = MajorityClassBaseline()
    model.fit(training_set())
    predictions = model.predict([rec(999, "anything at all", None)])
    assert predictions[0].colour is R
    assert predictions[0].confidence == pytest.approx(12 / 22)


def test_majority_on_skewed_data_scores_perfectly_on_safety_and_is_useless() -> None:
    """The trap this baseline exists to demonstrate.

    On RED-heavy data the majority classifier predicts RED for everyone, which
    gives a *perfect* missed_red_rate of 0.0 — while referring every healthy
    patient to hospital. It is the reason missed_red_rate is never reported
    without over_referral_rate beside it.
    """
    model = MajorityClassBaseline()
    model.fit(training_set())

    held_out = [rec(300, "x", R), rec(301, "y", G), rec(302, "z", Y)]
    predicted = [p.colour for p in model.predict(held_out)]
    truth = colours_of(held_out)

    assert missed_red_rate(truth, predicted) == pytest.approx(0.0)
    assert over_referral_rate(truth, predicted) == pytest.approx(2 / 3)


def test_majority_must_be_fitted_first() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        MajorityClassBaseline().predict([rec(1, "a", None)])


def test_majority_refuses_an_empty_training_set() -> None:
    with pytest.raises(ValueError, match="no labelled records"):
        MajorityClassBaseline().fit([rec(1, "a", None)])


# --- TF-IDF baseline ------------------------------------------------------


def test_tfidf_learns_something_from_the_wording() -> None:
    model = TfidfLogisticBaseline(seed=42)
    model.fit(training_set())
    prediction = model.predict([rec(900, "crushing chest pain and breathlessness", None)])[0]
    assert prediction.colour is R
    assert 0.0 <= prediction.confidence <= 1.0


def test_tfidf_is_deterministic_for_a_fixed_seed() -> None:
    first = TfidfLogisticBaseline(seed=42)
    first.fit(training_set())
    second = TfidfLogisticBaseline(seed=42)
    second.fit(training_set())

    probe = [rec(900, "persistent fever and cough for three days", None)]
    assert first.predict(probe)[0] == second.predict(probe)[0]


def test_tfidf_needs_at_least_two_classes() -> None:
    """A split containing only one colour must fail loudly, not fit silently."""
    single = [rec(i, "chest pain", R) for i in range(5)]
    with pytest.raises(ValueError, match="only.*needs at least two classes"):
        TfidfLogisticBaseline().fit(single)


def test_probabilities_sum_to_one() -> None:
    model = TfidfLogisticBaseline()
    model.fit(training_set())
    for row in model.predict_proba([rec(900, "sore throat", None)]):
        assert sum(row) == pytest.approx(1.0)


# --- the vitals ablation reaches the baseline -----------------------------


def test_vitals_change_the_text_the_baseline_sees() -> None:
    """The ablation must actually reach the model, not stop at the config."""
    from gramsaathi.eval.baselines import texts_for

    records = [rec(1, "chest pain", R, vitals=Vitals(heart_rate=130, spo2=88))]
    assert "heart rate 130" in texts_for(records, use_vitals=True)[0]
    assert "heart rate" not in texts_for(records, use_vitals=False)[0]


def test_vitals_arms_are_identical_when_nothing_was_measured() -> None:
    """The village case: no instruments means the ablation is a no-op."""
    from gramsaathi.eval.baselines import texts_for

    records = [rec(1, "chest pain", R)]
    assert texts_for(records, True) == texts_for(records, False)


# --- registry -------------------------------------------------------------


def test_build_baseline_by_name() -> None:
    assert isinstance(build_baseline("majority"), MajorityClassBaseline)
    assert isinstance(build_baseline("tfidf_logreg", seed=7), TfidfLogisticBaseline)


def test_unknown_baseline_names_the_available_ones() -> None:
    with pytest.raises(KeyError, match="majority"):
        build_baseline("no_such_model")
