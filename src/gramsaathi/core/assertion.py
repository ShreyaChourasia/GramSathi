"""Decide whether a detected symptom is actually present.

Finding the word "bukhar" in "bukhar nahi hai" is easy. Knowing the family just
told you there is *no* fever is the part that matters, and it is the difference
between a rule firing and not firing.

Built on medspaCy's ConText, with three departures that the standard algorithm
does not handle and that matter here:

1. **Hindi negation runs BACKWARD.** English looks forward ("no fever"); Hindi
   looks back ("bukhar nahi hai"). A forward-only rule set reads that sentence
   as fever *present* — the exact opposite of what was said.

2. **A trigger inside a concept must not negate it.** The natural Hinglish for
   an IMNCI danger sign is "doodh nahi pi raha" (not drinking milk). The
   concept *is* the inability, and its own text contains "nahi". Off-the-shelf
   ConText marks it NEGATED and the danger sign silently disappears. We suppress
   any modifier whose trigger lies inside the concept it would modify.

3. **Experiencer is resolved against the patient, not the speaker.** A son says
   "Papa ke seene mein dard hai". Standard ConText tags "Papa" as a family
   experiencer and discards the symptom — but Papa *is* the patient. The intake
   form records who the patient is, and that is what we compare against.

Deterministic and offline: the pipeline is a blank tokenizer plus rules read
from `configs/assertion_rules.yaml`. No model download, no network (Hard Rule 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from medspacy.context import ConTextRule
from spacy.tokens import Doc, Span

from gramsaathi.core.concepts import ConceptMatch, ConceptMatcher, default_matcher

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULES = REPO_ROOT / "configs" / "assertion_rules.yaml"


class Assertion(StrEnum):
    """What the text says about a concept.

    Only ASSERTED concepts may trigger a danger-sign rule. Everything else is
    kept and reported — a reviewer needs to see that "bukhar nahi hai" was
    understood as a denial, not that fever was never noticed.
    """

    ASSERTED = "ASSERTED"
    NEGATED = "NEGATED"
    HYPOTHETICAL = "HYPOTHETICAL"
    HISTORICAL = "HISTORICAL"
    OTHER_PERSON = "OTHER_PERSON"


# medspaCy category -> our assertion status.
_CATEGORY_TO_ASSERTION: dict[str, Assertion] = {
    "NEGATED_EXISTENCE": Assertion.NEGATED,
    "HYPOTHETICAL": Assertion.HYPOTHETICAL,
    "HISTORICAL": Assertion.HISTORICAL,
}

# When several modifiers hit one concept, the most suppressive wins. Ordered
# most-suppressive first: a symptom that is both denied and historical is
# denied.
_PRECEDENCE: tuple[Assertion, ...] = (
    Assertion.NEGATED,
    Assertion.OTHER_PERSON,
    Assertion.HYPOTHETICAL,
    Assertion.HISTORICAL,
    Assertion.ASSERTED,
)


@dataclass(frozen=True)
class PatientContext:
    """Who the patient is, from the intake form.

    `relation` is the patient's relationship *to the speaker* — "self" when the
    patient is talking, "father" when a son is describing his father. It is the
    anchor for experiencer resolution, and it comes from a form field rather
    than from the text, because the text cannot reliably tell us.
    """

    relation: str = "self"
    age_years: int | None = None
    sex: str | None = None
    pregnant: bool | None = None


@dataclass(frozen=True)
class AssertedConcept:
    """A concept with its assertion status and the evidence for it."""

    concept_id: str
    text: str
    start_char: int
    end_char: int
    language: str
    assertion: Assertion
    trigger: str = ""
    via: str = "phrase"

    @property
    def is_asserted(self) -> bool:
        return self.assertion is Assertion.ASSERTED


def _flatten(block: dict[str, list[str]] | None) -> list[str]:
    """All surface forms in a language-keyed block, longest first.

    Longest first so "nahi hai" is tried before bare "nahi" — otherwise the
    shorter trigger matches and the recorded evidence is less specific than it
    could be.
    """
    if not block:
        return []
    forms = [form for forms in block.values() for form in forms]

    # YAML 1.1 turns a bare `no`, `yes`, `on` or `off` into a boolean, which
    # silently removes a trigger word rather than failing. Catch it loudly:
    # a missing negation trigger is a symptom read as present when it was denied.
    bad = [f for f in forms if not isinstance(f, str)]
    if bad:
        raise TypeError(
            f"non-string trigger(s) {bad!r} in the assertion rules — quote them in the "
            "YAML (YAML 1.1 reads bare no/yes/on/off as booleans)"
        )
    return sorted(set(forms), key=lambda f: (-len(f), f))


def load_rules(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DEFAULT_RULES).read_text(encoding="utf-8"))


def build_context_rules(raw: dict[str, Any]) -> list[ConTextRule]:
    """Turn the YAML into medspaCy rules, preserving direction.

    `direction` is the whole point of this function. Anything under `backward`
    becomes a BACKWARD rule, which is what Hindi needs and what off-the-shelf
    ConText does not give you.
    """
    categories = {
        "negation": "NEGATED_EXISTENCE",
        "hypothetical": "HYPOTHETICAL",
        "historical": "HISTORICAL",
    }
    directions = {"backward": "BACKWARD", "forward": "FORWARD", "forward_en": "FORWARD"}

    rules: list[ConTextRule] = []
    for key, category in categories.items():
        block = raw.get(key, {})
        for direction_key, direction in directions.items():
            for literal in _flatten(block.get(direction_key)):
                rules.append(ConTextRule(literal, category, direction=direction))
    return rules


def build_family_index(raw: dict[str, Any]) -> dict[str, str]:
    """Map every family word to its canonical relation, lowercased."""
    index: dict[str, str] = {}
    for relation, block in raw.get("family_terms", {}).items():
        for forms in block.values():
            for form in forms:
                index[form.lower()] = relation
    return index


class AssertionEngine:
    """Concept detection plus assertion, in one deterministic pass."""

    def __init__(
        self,
        matcher: ConceptMatcher | None = None,
        rules_path: Path | None = None,
    ) -> None:
        self.matcher = matcher or default_matcher()
        self.raw_rules = load_rules(rules_path)
        self.family = build_family_index(self.raw_rules)
        self.nlp = self.matcher.nlp

        if "medspacy_context" not in self.nlp.pipe_names:
            self.nlp.add_pipe(
                "medspacy_context",
                config={"rules": None, "max_scope": int(self.raw_rules.get("max_scope", 8))},
            )
        context = self.nlp.get_pipe("medspacy_context")
        context.add(build_context_rules(self.raw_rules))

    # -- experiencer -------------------------------------------------------

    def _relation_before(self, doc: Doc, concept: ConceptMatch) -> str | None:
        """The nearest family word at or before the concept, as a relation.

        Nearest-preceding rather than anywhere-in-sentence, because "Papa ko
        dard hai, bhai ko bukhar" names two people and each symptom belongs to
        the one mentioned just before it.
        """
        nearest: tuple[int, str] | None = None
        for token in doc:
            if token.idx >= concept.end_char:
                break
            relation = self.family.get(token.text.lower())
            if relation is not None and (nearest is None or token.idx > nearest[0]):
                nearest = (token.idx, relation)
        return nearest[1] if nearest else None

    def _experiencer(self, doc: Doc, concept: ConceptMatch, patient: PatientContext) -> bool:
        """True when the concept belongs to someone other than the patient.

        The comparison is against the recorded patient, which is why "Papa ke
        seene mein dard" is the patient's symptom when the form says the patient
        is the father, and someone else's when it says the patient is the child.
        """
        relation = self._relation_before(doc, concept)
        if relation is None:
            return False  # nobody named: assume the patient
        return relation != patient.relation

    # -- main entry point --------------------------------------------------

    def analyse(self, text: str, patient: PatientContext | None = None) -> list[AssertedConcept]:
        """Find concepts in `text` and decide the assertion status of each."""
        patient = patient or PatientContext()
        doc = self.nlp.make_doc(text)
        for name in self.nlp.pipe_names:
            if name == "sentencizer":
                doc = self.nlp.get_pipe(name)(doc)

        concepts = self.matcher.find_in_doc(doc)
        if not concepts:
            return []

        spans: list[Span] = []
        for concept in concepts:
            span = doc.char_span(
                concept.start_char,
                concept.end_char,
                label=concept.concept_id,
                alignment_mode="expand",
            )
            if span is not None:
                spans.append(span)
        doc.ents = spans
        doc = self.nlp.get_pipe("medspacy_context")(doc)

        by_span = {(s.start_char, s.end_char): s for s in doc.ents}

        # Collect every (concept, modifier) pair before deciding anything, so a
        # BACKWARD trigger can be narrowed to its nearest concept below.
        pairs: list[tuple[int, Assertion, str, str, int]] = []
        for index, concept in enumerate(concepts):
            span = by_span.get((concept.start_char, concept.end_char))
            if span is None:
                continue
            for modifier in getattr(span._, "modifiers", ()):
                # medspaCy reports the trigger as a (start, end) token-index
                # pair, not a Span, so convert before comparing offsets.
                start_token, end_token = modifier.modifier_span
                trigger_span = doc[start_token:end_token]

                # GUARD: a trigger inside a PHRASE concept must not modify it.
                # "doodh nahi pi raha" is a lexicon entry whose own wording
                # contains "nahi" — the concept *is* the inability, so treating
                # that word as a denial makes the danger sign disappear.
                #
                # Restricted to phrase matches on purpose. In a composite the
                # span is assembled from a site and a sensation, and anything
                # between them is incidental filler: in "khoon nahi beh raha"
                # the "nahi" is a real denial and must still apply.
                if (
                    concept.via == "phrase"
                    and trigger_span.start_char >= concept.start_char
                    and trigger_span.end_char <= concept.end_char
                ):
                    continue
                mapped = _CATEGORY_TO_ASSERTION.get(modifier.category)
                if mapped is not None:
                    pairs.append(
                        (
                            index,
                            mapped,
                            trigger_span.text,
                            str(modifier.direction).upper(),
                            trigger_span.start_char,
                        )
                    )

        pairs = self._nearest_concept_only(pairs, concepts)

        grouped: dict[int, list[tuple[Assertion, str]]] = {}
        for index, assertion, trigger, _, _ in pairs:
            grouped.setdefault(index, []).append((assertion, trigger))

        results: list[AssertedConcept] = []
        for index, concept in enumerate(concepts):
            candidates = list(grouped.get(index, []))
            if self._experiencer(doc, concept, patient):
                candidates.append(
                    (Assertion.OTHER_PERSON, self._relation_before(doc, concept) or "")
                )
            assertion, trigger = (
                min(candidates, key=lambda c: _PRECEDENCE.index(c[0]))
                if candidates
                else (Assertion.ASSERTED, "")
            )
            results.append(
                AssertedConcept(
                    concept_id=concept.concept_id,
                    text=concept.text,
                    start_char=concept.start_char,
                    end_char=concept.end_char,
                    language=concept.language,
                    assertion=assertion,
                    trigger=trigger,
                    via=concept.via,
                )
            )

        return sorted(results, key=lambda r: (r.start_char, r.concept_id))

    @staticmethod
    def _nearest_concept_only(
        pairs: list[tuple[int, Assertion, str, str, int]],
        concepts: list[ConceptMatch],
    ) -> list[tuple[int, Assertion, str, str, int]]:
        """A BACKWARD trigger modifies only the concept nearest to it.

        Without this, "saans phool rahi hai, bukhar nahi hai" lets the trailing
        "nahi hai" reach back over *both* symptoms and deny the breathlessness
        as well as the fever — turning a RED presentation into nothing.

        Hindi negation denies the thing immediately before it. medspaCy scopes
        by token window, which is right for English and too blunt here, so we
        narrow BACKWARD triggers to their closest preceding concept. FORWARD
        triggers are left alone: "no fever or cough" denies several things by
        design.
        """
        if not any(p[3] == "BACKWARD" for p in pairs):
            return pairs

        keep: set[tuple[int, int, str]] = set()
        by_trigger: dict[tuple[int, str], list[int]] = {}
        for index, assertion, _, direction, trigger_start in pairs:
            if direction != "BACKWARD":
                continue
            by_trigger.setdefault((trigger_start, assertion.value), []).append(index)

        for (trigger_start, category), reached in by_trigger.items():
            # A concept whose own span CONTAINS the trigger wins outright. In
            # "seene mein dard hai lekin saans NAHI phool rahi" the negation sits
            # inside the breathlessness composite, and it plainly denies the
            # breathlessness — not the chest pain that merely happens to end
            # earlier. Without this the two swap, which is worse than useless.
            containing = [
                i for i in reached if concepts[i].start_char <= trigger_start < concepts[i].end_char
            ]
            if containing:
                chosen = min(containing, key=lambda i: concepts[i].start_char)
            else:
                preceding = [
                    (concepts[i].end_char, i)
                    for i in reached
                    if concepts[i].end_char <= trigger_start
                ]
                chosen = (
                    max(preceding)[1]
                    if preceding
                    else max(reached, key=lambda i: concepts[i].end_char)
                )
            keep.add((chosen, trigger_start, category))

        return [p for p in pairs if p[3] != "BACKWARD" or (p[0], p[4], p[1].value) in keep]

    def asserted_ids(self, text: str, patient: PatientContext | None = None) -> list[str]:
        """Just the concept ids that are actually present — what rules consume."""
        seen: list[str] = []
        for result in self.analyse(text, patient):
            if result.is_asserted and result.concept_id not in seen:
                seen.append(result.concept_id)
        return seen


@lru_cache(maxsize=1)
def default_engine() -> AssertionEngine:
    """Shared engine. Cached: building the rule set is not free."""
    return AssertionEngine()
