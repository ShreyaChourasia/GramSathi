"""The clarification agent: asks up to three questions that could change the answer.

**Near-miss rules are the whole idea.** A rule is a near miss when some of its
conditions hold and one does not. Asking about that missing condition is the
only question whose answer can change the colour — everything else is
conversation an ASHA worker does not have time for.

Questions are ranked by the severity of the rule they would complete, so a
budget of three is spent on the ones that could reveal a RED.

The LLM is optional here and only phrases things; the *selection* is
deterministic. That is deliberate: which question to ask is a safety-relevant
decision, and it should not change because a model sampled differently. With
Ollama down, the scripted question tree is not a degraded mode — it is the same
questions in a fixed order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from gramsaathi.core.assertion import AssertedConcept, Assertion, PatientContext
from gramsaathi.core.knowledge import DangerSignRule, default_rules
from gramsaathi.core.labels import rank

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QUESTIONS = REPO_ROOT / "configs" / "questions.yaml"

# Answers we accept from an ASHA worker, in three languages.
YES = {"y", "yes", "haan", "han", "ha", "हाँ", "हां", "ji", "ji haan", "1", "true"}
NO = {"n", "no", "nahi", "nahin", "nai", "नहीं", "नही", "0", "false"}
UNKNOWN = {"", "?", "dk", "pata nahi", "unknown", "skip", "पता नहीं"}


@dataclass(frozen=True)
class Question:
    """One clarification question, in three languages."""

    concept: str
    en: str
    hi: str
    hi_latn: str
    invert: bool = False
    status: str = "draft_needs_clinician_signoff"

    def text(self, language: str = "hi_latn") -> str:
        return {"en": self.en, "hi": self.hi, "hi_latn": self.hi_latn}.get(language, self.en)

    def interpret(self, answer: str) -> Assertion | None:
        """Turn a spoken answer into an assertion about this concept.

        `invert` handles questions phrased positively for the asker's comfort —
        "is the person awake?" where a NO means `unconscious` is present. The
        flag is applied in exactly one place, here, so the inversion cannot be
        implemented inconsistently elsewhere.
        """
        normalised = answer.strip().lower()
        if normalised in UNKNOWN:
            return None
        if normalised in YES:
            return Assertion.ASSERTED if not self.invert else Assertion.NEGATED
        if normalised in NO:
            return Assertion.NEGATED if not self.invert else Assertion.ASSERTED
        return None


@dataclass(frozen=True)
class NearMiss:
    """A rule that would fire if one more thing were true."""

    rule: DangerSignRule
    missing: tuple[str, ...]
    satisfied: tuple[str, ...]

    @property
    def gap(self) -> int:
        return len(self.missing)


def load_questions(path: Path | None = None) -> tuple[list[Question], dict[str, Any]]:
    raw = yaml.safe_load((path or DEFAULT_QUESTIONS).read_text(encoding="utf-8"))
    questions = [
        Question(
            concept=entry["concept"],
            en=entry["en"],
            hi=entry["hi"],
            hi_latn=entry["hi_latn"],
            invert=bool(entry.get("invert", False)),
            status=entry.get("status", "draft_needs_clinician_signoff"),
        )
        for entry in raw["questions"]
    ]
    return questions, raw


def find_near_misses(
    concepts: list[AssertedConcept],
    patient: PatientContext,
    rules: list[DangerSignRule] | None = None,
    max_gap: int = 1,
) -> list[NearMiss]:
    """Rules that need `max_gap` or fewer extra concepts to fire.

    Only ASSERTED concepts count as satisfied, and a concept the family
    explicitly DENIED is not treated as missing — they already answered that
    question, and asking again would be both annoying and a way to talk someone
    out of a denial.

    Demographic conditions are respected: there is no point asking a child
    question when the patient is 58.
    """
    available = rules if rules is not None else default_rules()
    asserted = {c.concept_id for c in concepts if c.is_asserted}
    settled = {c.concept_id for c in concepts}  # anything already mentioned either way

    near: list[NearMiss] = []
    for rule in available:
        if not rule.demographics_satisfied(patient):
            continue
        if rule.matches(asserted, patient):
            continue  # already fires; nothing to ask

        required = set(rule.all_of) if rule.all_of else set()
        any_of = set(rule.any_of)

        if required:
            missing = required - asserted
            # A rule with any_of as well needs one of those too.
            if any_of and not (any_of & asserted):
                missing |= {sorted(any_of - settled)[0]} if any_of - settled else set()
        elif any_of:
            missing = any_of - settled
            if not missing:
                continue
            missing = {sorted(missing)[0]}  # asking about one is enough
        else:
            continue

        missing -= settled  # never re-ask something already answered
        if missing and len(missing) <= max_gap:
            near.append(
                NearMiss(
                    rule=rule,
                    missing=tuple(sorted(missing)),
                    satisfied=tuple(sorted(rule.required_concepts & asserted)),
                )
            )

    # Most severe rule first, then smallest gap, then id for determinism.
    return sorted(near, key=lambda n: (-rank(n.rule.level), n.gap, n.rule.id))


def select_questions(
    near_misses: list[NearMiss],
    questions: list[Question],
    max_questions: int = 3,
) -> list[tuple[Question, NearMiss]]:
    """Pick which questions to ask, most valuable first, without repeating a concept."""
    by_concept = {q.concept: q for q in questions}
    chosen: list[tuple[Question, NearMiss]] = []
    seen: set[str] = set()

    for near in near_misses:
        for concept in near.missing:
            question = by_concept.get(concept)
            if question is None or concept in seen:
                continue
            chosen.append((question, near))
            seen.add(concept)
            if len(chosen) >= max_questions:
                return chosen
    return chosen


@dataclass
class IntakeResult:
    """What was asked, what came back, and what it added."""

    asked: list[dict[str, str]] = field(default_factory=list)
    new_concepts: list[AssertedConcept] = field(default_factory=list)
    questions_used: int = 0
    seconds_used: float = 0.0
    fallback: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def changed_anything(self) -> bool:
        return any(c.is_asserted for c in self.new_concepts)


@lru_cache(maxsize=1)
def default_questions() -> tuple[list[Question], dict[str, Any]]:
    return load_questions()
