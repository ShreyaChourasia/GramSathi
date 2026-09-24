"""Concept matching: phrases, composites, and the false positives they invite."""

from __future__ import annotations

import pytest

from gramsaathi.core.concepts import ConceptMatcher, load_composites, load_lexicon


@pytest.fixture(scope="module")
def matcher() -> ConceptMatcher:
    return ConceptMatcher()


def ids(matcher: ConceptMatcher, text: str) -> list[str]:
    return [m.concept_id for m in matcher.find(text)]


# --- lexicon hygiene ------------------------------------------------------


def test_every_concept_is_draft_with_a_source() -> None:
    """Clinical content rules: nothing is final and nothing is unsourced."""
    for definition in load_lexicon():
        assert definition.status == "draft_needs_clinician_signoff", definition.id
        assert definition.source, definition.id


def test_all_surface_forms_are_strings() -> None:
    """YAML 1.1 turns a bare `no`/`yes`/`on` into a boolean, silently losing a form."""
    for definition in load_lexicon():
        for form, _ in definition.all_forms():
            assert isinstance(form, str), f"{definition.id}: {form!r}"


def test_the_seed_concepts_from_the_build_plan_exist() -> None:
    present = {d.id for d in load_lexicon()} | {c.id for c in load_composites()}
    for required in (
        "chest_pain",
        "breathlessness",
        "fever",
        "vomiting",
        "convulsions",
        "unconscious",
        "bleeding",
        "snakebite",
        "unable_to_drink",
    ):
        assert required in present


# --- phrase matching ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("chest pain and shortness of breath", ["chest_pain", "breathlessness"]),
        ("bukhar hai", ["fever"]),
        ("बुखार है", ["fever"]),
        ("ulti ho rahi hai", ["vomiting"]),
        ("saanp ne kaata hai", ["snakebite"]),
    ],
)
def test_phrase_matches(matcher: ConceptMatcher, text: str, expected: list[str]) -> None:
    assert ids(matcher, text) == expected


def test_matching_is_case_insensitive(matcher: ConceptMatcher) -> None:
    assert ids(matcher, "CHEST PAIN") == ids(matcher, "chest pain") == ["chest_pain"]


def test_character_offsets_point_into_the_original_text(matcher: ConceptMatcher) -> None:
    """Offsets must survive case-insensitive matching, or the audit trail lies."""
    text = "Patient has CHEST PAIN today"
    match = matcher.find(text)[0]
    assert text[match.start_char : match.end_char] == "CHEST PAIN"


# --- composite matching ---------------------------------------------------


def test_composite_survives_interposed_words(matcher: ConceptMatcher) -> None:
    """The failure that motivated composites: real speech puts words in between."""
    assert "chest_pain" in ids(matcher, "seene mein subah se bhaaripan hai")


def test_composite_works_in_either_order(matcher: ConceptMatcher) -> None:
    assert "chest_pain" in ids(matcher, "dard seene mein ho raha hai")


def test_sensation_attaches_to_the_nearest_site(matcher: ConceptMatcher) -> None:
    """'pain in the abdomen, chest is fine' must not report chest pain."""
    found = ids(matcher, "pet mein dard hai lekin seena theek hai")
    assert "severe_abdominal_pain" in found
    assert "chest_pain" not in found


def test_two_sites_two_sensations_are_assigned_separately(matcher: ConceptMatcher) -> None:
    found = ids(matcher, "seene mein dard aur pet mein bhi dard")
    assert "chest_pain" in found
    assert "severe_abdominal_pain" in found


def test_a_site_word_alone_is_not_a_concept(matcher: ConceptMatcher) -> None:
    """'chest' on its own says nothing; only site + sensation does."""
    assert ids(matcher, "seena aur pet") == []


def test_distant_words_do_not_compose(matcher: ConceptMatcher) -> None:
    far = "seene ki baat chhodiye woh to bilkul theek tha magar kal raat ko dard shuru hua"
    assert "chest_pain" not in ids(matcher, far)


# --- overlap resolution ---------------------------------------------------


def test_longest_match_wins(matcher: ConceptMatcher) -> None:
    """Otherwise one symptom is counted twice and a two-concept rule fires on it."""
    matches = matcher.find("seene mein dard")
    assert len(matches) == 1
    assert matches[0].concept_id == "chest_pain"


def test_phrase_beats_composite_on_a_tie(matcher: ConceptMatcher) -> None:
    """A reviewer should see the exact phrase, not an assembled window."""
    assert matcher.find("seene mein dard")[0].via == "phrase"


def test_results_are_ordered_by_position(matcher: ConceptMatcher) -> None:
    found = matcher.find("bukhar hai aur ulti ho rahi hai aur behosh hai")
    assert [m.start_char for m in found] == sorted(m.start_char for m in found)


def test_matching_is_deterministic(matcher: ConceptMatcher) -> None:
    text = "Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai"
    first = [(m.concept_id, m.start_char, m.end_char) for m in matcher.find(text)]
    for _ in range(10):
        assert [(m.concept_id, m.start_char, m.end_char) for m in matcher.find(text)] == first


def test_empty_and_unrelated_text_find_nothing(matcher: ConceptMatcher) -> None:
    assert matcher.find("") == []
    assert matcher.find("namaste kaise ho aap") == []
