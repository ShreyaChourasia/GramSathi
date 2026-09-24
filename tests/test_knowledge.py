"""Danger-sign rules, the assertion gate, and the escalate-only override."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gramsaathi.core.assertion import (
    AssertedConcept,
    Assertion,
    AssertionEngine,
    PatientContext,
)
from gramsaathi.core.knowledge import (
    highest_level,
    knowledge_sentences,
    load_rules,
    match_rules,
)
from gramsaathi.core.labels import Colour
from gramsaathi.core.override import apply_override

ALL_CONCEPT_IDS = sorted({c for r in load_rules() for c in r.required_concepts})


def concept(concept_id: str, assertion: Assertion = Assertion.ASSERTED) -> AssertedConcept:
    return AssertedConcept(
        concept_id=concept_id,
        text=concept_id,
        start_char=0,
        end_char=len(concept_id),
        language="en",
        assertion=assertion,
    )


# --- rules file hygiene ---------------------------------------------------


def test_every_rule_is_draft_with_a_source() -> None:
    for rule in load_rules():
        assert rule.status == "draft_needs_clinician_signoff", rule.id
        assert rule.source, rule.id
        assert rule.knowledge_sentence.strip(), rule.id


def test_rule_ids_are_unique() -> None:
    ids = [r.id for r in load_rules()]
    assert len(ids) == len(set(ids))


def test_all_four_rule_groups_are_present() -> None:
    groups = {r.group for r in load_rules()}
    assert groups == {"imnci_child", "pregnancy", "adult_emergency", "rural_emergency"}


def test_no_rule_names_a_diagnosis_or_advises_treatment() -> None:
    """Hard Rule 10: screening and referral only.

    A blunt keyword check — it cannot prove compliance, only catch the obvious
    lapses. The clinician review is what actually decides this.
    """
    banned = ("give ", "take ", "dose", "mg", "tablet", "antibiotic", "diagnosis of", "you have")
    for rule in load_rules():
        lowered = rule.knowledge_sentence.lower()
        for word in banned:
            assert word not in lowered, f"{rule.id} may contain treatment advice: {word!r}"


def test_every_rule_references_concepts_that_exist() -> None:
    """A typo in a rule's concept id makes that rule silently unfirable."""
    from gramsaathi.core.concepts import load_composites, load_lexicon

    known = {d.id for d in load_lexicon()} | {c.id for c in load_composites()}
    for rule in load_rules():
        missing = rule.required_concepts - known
        assert not missing, f"{rule.id} references unknown concept(s) {missing}"


# --- the assertion gate: the point of Phase 3 -----------------------------


def test_only_asserted_concepts_can_fire_a_rule() -> None:
    adult = PatientContext(relation="self", age_years=58)
    asserted = [concept("chest_pain"), concept("breathlessness")]
    assert any(m.rule.id == "DS-020" for m in match_rules(asserted, adult))

    negated = [
        concept("chest_pain", Assertion.NEGATED),
        concept("breathlessness", Assertion.NEGATED),
    ]
    assert match_rules(negated, adult) == []


@pytest.mark.parametrize(
    "assertion",
    [Assertion.NEGATED, Assertion.HYPOTHETICAL, Assertion.HISTORICAL, Assertion.OTHER_PERSON],
)
def test_no_non_asserted_status_can_fire_a_rule(assertion: Assertion) -> None:
    patient = PatientContext(relation="self", age_years=58)
    assert match_rules([concept("chest_pain", assertion)], patient) == []


@given(
    asserted=st.lists(st.sampled_from(ALL_CONCEPT_IDS), max_size=4),
    negated=st.lists(st.sampled_from(ALL_CONCEPT_IDS), min_size=1, max_size=4),
    age=st.integers(min_value=0, max_value=95),
    pregnant=st.booleans(),
)
@settings(max_examples=150, deadline=None)
def test_property_adding_a_negated_concept_never_adds_a_rule_match(
    asserted: list[str], negated: list[str], age: int, pregnant: bool
) -> None:
    """The build plan's required property.

    Whatever the model does, a symptom the family DENIED must never be able to
    make a danger-sign rule fire. Stated as a property because an example-based
    test can only cover the combinations someone thought of.
    """
    patient = PatientContext(relation="self", age_years=age, pregnant=pregnant)
    base = [concept(c) for c in asserted]
    with_negations = base + [concept(c, Assertion.NEGATED) for c in negated]

    before = {m.rule.id for m in match_rules(base, patient)}
    after = {m.rule.id for m in match_rules(with_negations, patient)}
    assert after == before


# --- demographic conditions -----------------------------------------------


def test_unknown_age_blocks_an_age_conditional_rule() -> None:
    """MIMIC records have no age. A child rule must not fire on an unknown age —
    that would impute the very thing Hard Rule 7 forbids."""
    child_only = [concept("unable_to_drink")]
    assert any(m.rule.id == "DS-001" for m in match_rules(child_only, PatientContext(age_years=2)))
    assert not any(
        m.rule.id == "DS-001" for m in match_rules(child_only, PatientContext(age_years=None))
    )


def test_unknown_pregnancy_blocks_a_pregnancy_rule() -> None:
    bleeding = [concept("vaginal_bleeding")]
    assert any(
        m.rule.id == "DS-010"
        for m in match_rules(bleeding, PatientContext(age_years=25, pregnant=True))
    )
    assert not any(
        m.rule.id == "DS-010"
        for m in match_rules(bleeding, PatientContext(age_years=25, pregnant=None))
    )


def test_age_boundaries_are_inclusive_as_written() -> None:
    under_five = [concept("convulsions")]
    assert any(m.rule.id == "DS-003" for m in match_rules(under_five, PatientContext(age_years=5)))
    assert not any(
        m.rule.id == "DS-003" for m in match_rules(under_five, PatientContext(age_years=6))
    )


# --- ordering and output --------------------------------------------------


def test_matches_are_ordered_most_severe_first() -> None:
    patient = PatientContext(relation="self", age_years=58)
    matches = match_rules([concept("chest_pain"), concept("breathlessness")], patient)
    levels = [m.level for m in matches]
    assert levels == sorted(levels, key=lambda c: -["GREEN", "YELLOW", "RED"].index(c.value))
    assert matches[0].level is Colour.RED


def test_knowledge_sentences_are_deduplicated_and_ordered() -> None:
    patient = PatientContext(relation="self", age_years=58)
    sentences = knowledge_sentences(
        match_rules([concept("chest_pain"), concept("breathlessness")], patient)
    )
    assert len(sentences) == len(set(sentences))
    assert "life-threatening" in sentences[0]


def test_no_rules_means_an_empty_knowledge_prompt() -> None:
    """Silence is the honest representation of "no rule fired" — never filler."""
    assert knowledge_sentences([]) == []
    assert highest_level([]) is None


# --- the escalate-only override (Hard Rule 3) -----------------------------


def test_override_raises_but_never_lowers() -> None:
    patient = PatientContext(relation="self", age_years=58)
    matches = match_rules([concept("chest_pain"), concept("breathlessness")], patient)

    assert apply_override(Colour.GREEN, matches).level is Colour.RED
    assert apply_override(Colour.YELLOW, matches).level is Colour.RED
    assert apply_override(Colour.RED, matches).level is Colour.RED


def test_a_yellow_rule_never_lowers_a_red_model_output() -> None:
    patient = PatientContext(relation="self", age_years=58)
    yellow_only = [
        m for m in match_rules([concept("chest_pain")], patient) if m.level is Colour.YELLOW
    ]
    assert yellow_only
    assert apply_override(Colour.RED, yellow_only).level is Colour.RED


@given(
    model_level=st.sampled_from([Colour.GREEN, Colour.YELLOW, Colour.RED]),
    concepts=st.lists(st.sampled_from(ALL_CONCEPT_IDS), max_size=5),
    age=st.integers(min_value=0, max_value=95),
    pregnant=st.booleans(),
)
@settings(max_examples=200, deadline=None)
def test_property_override_is_escalate_only(
    model_level: Colour, concepts: list[str], age: int, pregnant: bool
) -> None:
    """Hard Rule 3, as a property over every reachable combination."""
    order = ["GREEN", "YELLOW", "RED"]
    patient = PatientContext(relation="self", age_years=age, pregnant=pregnant)
    matches = match_rules([concept(c) for c in concepts], patient)
    result = apply_override(model_level, matches)
    assert order.index(result.level.value) >= order.index(model_level.value)


def test_override_with_no_matches_changes_nothing() -> None:
    result = apply_override(Colour.GREEN, [])
    assert result.level is Colour.GREEN
    assert result.applied is False
    assert "No danger-sign rule" in result.explanation


def test_override_credits_only_the_rules_that_reached_the_final_level() -> None:
    patient = PatientContext(relation="self", age_years=58)
    matches = match_rules([concept("chest_pain"), concept("breathlessness")], patient)
    result = apply_override(Colour.GREEN, matches)
    assert "DS-020" in result.triggered_by
    assert all(
        next(m for m in matches if m.rule.id == rid).level is Colour.RED
        for rid in result.triggered_by
    )


def test_override_rejects_grey() -> None:
    """Abstention is not a point on the severity scale."""
    with pytest.raises(ValueError, match="Abstention is not"):
        apply_override(Colour.GREY, [])


# --- the worked example from the build plan -------------------------------


def test_the_worked_example_end_to_end() -> None:
    """The example the build plan requires Phase 3 to handle.

    "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai,
     bukhar nahi hai", patient = father, age 58
      -> chest heaviness ASSERTED, breathlessness ASSERTED, fever NEGATED
      -> adult chest-discomfort-with-breathlessness rule matches -> RED
    """
    text = "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai"
    patient = PatientContext(relation="father", age_years=58)

    concepts = AssertionEngine().analyse(text, patient)
    status = {c.concept_id: c.assertion for c in concepts}

    assert status["chest_pain"] is Assertion.ASSERTED
    assert status["breathlessness"] is Assertion.ASSERTED
    assert status["fever"] is Assertion.NEGATED

    matches = match_rules(concepts, patient)
    assert any(m.rule.id == "DS-020" for m in matches)
    assert highest_level(matches) is Colour.RED
    assert apply_override(Colour.GREEN, matches).level is Colour.RED

    # And the denied fever must not have contributed anything.
    assert not any("fever" in m.matched_concepts for m in matches)
