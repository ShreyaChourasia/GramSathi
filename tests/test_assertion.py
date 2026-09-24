"""Assertion: the core research contribution, and the traps it has to survive."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gramsaathi.core.assertion import (
    Assertion,
    AssertionEngine,
    PatientContext,
    build_context_rules,
    load_rules,
)

STRESS_SET = Path(__file__).resolve().parents[1] / "evalsets" / "negation_stress.csv"


@pytest.fixture(scope="module")
def engine() -> AssertionEngine:
    return AssertionEngine()


def status_of(engine: AssertionEngine, text: str, concept: str, **kw) -> str:
    for result in engine.analyse(text, PatientContext(**kw)):
        if result.concept_id == concept:
            return result.assertion.value
    return "NOT_DETECTED"


# --- the property that defines this phase ---------------------------------


def test_hindi_negation_runs_backward(engine: AssertionEngine) -> None:
    """The single most important behaviour in Phase 3.

    A forward-only rule set reads "bukhar nahi hai" as fever PRESENT, which is
    the exact opposite of what the family said.
    """
    assert status_of(engine, "bukhar nahi hai", "fever") == "NEGATED"
    assert status_of(engine, "बुखार नहीं है", "fever") == "NEGATED"
    assert status_of(engine, "bukhar hai", "fever") == "ASSERTED"


def test_english_negation_still_runs_forward(engine: AssertionEngine) -> None:
    assert status_of(engine, "no fever", "fever") == "NEGATED"
    assert status_of(engine, "denies chest pain", "chest_pain") == "NEGATED"


def test_backward_negation_does_not_reach_past_the_nearest_concept(
    engine: AssertionEngine,
) -> None:
    """Without this, a trailing "nahi hai" denies every symptom before it and a
    RED presentation silently becomes nothing."""
    text = "saans phool rahi hai, bukhar nahi hai"
    assert status_of(engine, text, "breathlessness") == "ASSERTED"
    assert status_of(engine, text, "fever") == "NEGATED"


def test_forward_negation_may_still_span_several_concepts(
    engine: AssertionEngine,
) -> None:
    """ "no fever or vomiting" denies both, by design — the narrowing applies
    only to BACKWARD triggers."""
    assert status_of(engine, "no fever or vomiting", "fever") == "NEGATED"
    assert status_of(engine, "no fever or vomiting", "vomiting") == "NEGATED"


# --- the "negation inside the concept" trap -------------------------------


def test_a_concept_whose_own_wording_contains_nahi_is_not_negated(
    engine: AssertionEngine,
) -> None:
    """ "doodh nahi pi raha" IS the IMNCI danger sign, not a denial of one.

    Off-the-shelf ConText marks it NEGATED and the danger sign vanishes — a
    RED-level failure that produces no error and no log entry.
    """
    assert status_of(engine, "bacha doodh nahi pi raha", "unable_to_drink", relation="child") == (
        "ASSERTED"
    )
    assert status_of(engine, "pani nahi pi raha", "unable_to_drink", relation="child") == (
        "ASSERTED"
    )


def test_an_incidental_nahi_inside_a_composite_still_negates(
    engine: AssertionEngine,
) -> None:
    """The other side of the same coin. In "khoon nahi beh raha" the "nahi" is a
    real denial, not part of the concept's definition — so it must apply."""
    assert status_of(engine, "khoon nahi beh raha", "bleeding") == "NEGATED"
    assert status_of(engine, "khoon beh raha hai", "bleeding") == "ASSERTED"


# --- experiencer, resolved against the patient not the speaker -------------


def test_the_narrator_is_often_not_the_patient(engine: AssertionEngine) -> None:
    """ "Papa ke seene mein dard hai" is the PATIENT's symptom when the intake
    form says the patient is the father. Standard ConText discards it as a
    family mention, which is exactly wrong."""
    text = "Papa ke seene mein dard hai"
    assert status_of(engine, text, "chest_pain", relation="father") == "ASSERTED"
    assert status_of(engine, text, "chest_pain", relation="self") == "OTHER_PERSON"
    assert status_of(engine, text, "chest_pain", relation="child") == "OTHER_PERSON"


def test_inflected_family_words_are_recognised(engine: AssertionEngine) -> None:
    """Hindi nouns inflect: bacha -> bache. A missed family word attributes the
    symptom to the wrong person."""
    assert status_of(engine, "bache ko bukhar hai", "fever", relation="child") == "ASSERTED"
    assert status_of(engine, "bache ko bukhar hai", "fever", relation="self") == "OTHER_PERSON"


def test_a_neighbour_is_never_the_patient(engine: AssertionEngine) -> None:
    assert status_of(engine, "padosi ko bukhar hai", "fever", relation="self") == "OTHER_PERSON"


def test_no_person_named_means_the_patient(engine: AssertionEngine) -> None:
    assert status_of(engine, "bukhar hai", "fever", relation="self") == "ASSERTED"


# --- other assertion categories -------------------------------------------


def test_hypothetical_and_historical(engine: AssertionEngine) -> None:
    assert status_of(engine, "shayad bukhar hai", "fever") == "HYPOTHETICAL"
    assert status_of(engine, "bukhar ho sakta hai", "fever") == "HYPOTHETICAL"
    assert status_of(engine, "daura pada tha pichhle saal", "convulsions") == "HISTORICAL"
    assert status_of(engine, "history of convulsions", "convulsions") == "HISTORICAL"


def test_negation_beats_a_weaker_modifier(engine: AssertionEngine) -> None:
    """When several modifiers hit one concept the most suppressive wins."""
    assert status_of(engine, "pehle bukhar tha lekin ab bukhar nahi hai", "fever") in {
        "NEGATED",
        "HISTORICAL",
    }


# --- rules file hygiene ---------------------------------------------------


def test_rules_build_without_losing_a_trigger() -> None:
    rules = build_context_rules(load_rules())
    literals = {r.literal.lower() for r in rules}
    assert "nahi hai" in literals
    assert "no" in literals, "bare `no` was probably eaten by YAML boolean parsing"
    assert any(r.direction == "BACKWARD" for r in rules)
    assert any(r.direction == "FORWARD" for r in rules)


def test_hindi_negation_triggers_are_backward() -> None:
    """A FORWARD "nahi" would invert every Hindi denial in the system."""
    for rule in build_context_rules(load_rules()):
        if rule.literal.lower() in {"nahi", "nahi hai", "नहीं", "नहीं है"}:
            assert rule.direction == "BACKWARD", rule.literal


# --- determinism ----------------------------------------------------------


def test_analysis_is_deterministic(engine: AssertionEngine) -> None:
    text = "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai"
    patient = PatientContext(relation="father", age_years=58)
    first = [(r.concept_id, r.assertion) for r in engine.analyse(text, patient)]
    for _ in range(10):
        assert [(r.concept_id, r.assertion) for r in engine.analyse(text, patient)] == first


# --- the whole stress set -------------------------------------------------


def _stress_rows() -> list[dict[str, str]]:
    return list(csv.DictReader(STRESS_SET.open(encoding="utf-8")))


@pytest.mark.parametrize("row", _stress_rows(), ids=lambda r: r["id"])
def test_negation_stress_item(engine: AssertionEngine, row: dict[str, str]) -> None:
    """Every hand-written item, as its own test so a failure names the item.

    NOTE: these items were drafted by the assistant, not a native speaker, and
    the same assistant wrote the lexicon. Passing them proves internal
    consistency and catches regressions — it is NOT evidence of real-world
    accuracy. See evalsets/README.md.
    """
    actual = status_of(
        engine,
        row["text"],
        row["concept_id"],
        relation=row["patient_relation"],
        age_years=int(row["patient_age"]) if row["patient_age"] else None,
    )
    assert actual == row["expected_assertion"], f"{row['id']}: {row['note']}"


def test_stress_set_covers_all_three_languages() -> None:
    languages = {row["language"] for row in _stress_rows()}
    assert languages == {"en", "hi", "hi_latn"}


def test_assertion_enum_has_the_five_required_statuses() -> None:
    assert {a.value for a in Assertion} == {
        "ASSERTED",
        "NEGATED",
        "HYPOTHETICAL",
        "HISTORICAL",
        "OTHER_PERSON",
    }
