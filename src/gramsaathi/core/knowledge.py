"""Match danger-sign rules against asserted concepts and build knowledge sentences.

This is the replacement for KUTS's vitals-derived knowledge layer, and it is the
project's research contribution. KUTS builds its clinical knowledge prompt from
measured vital signs; a village has no instruments, so that layer would be empty.
We build ours from the symptoms the family actually reported.

The gate is the important part: **only ASSERTED concepts are eligible.** A denied
symptom ("bukhar nahi hai"), a hypothetical one, a historical one, or one
belonging to someone else can never satisfy a rule condition. Without that gate,
detecting the word "bukhar" would be enough to fire a fever rule on a sentence
that said there was no fever.

Deterministic throughout: same input, same rules, same output order (Hard Rule 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from gramsaathi.core.assertion import AssertedConcept, PatientContext
from gramsaathi.core.labels import Colour, rank

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULES = REPO_ROOT / "configs" / "danger_signs.yaml"


@dataclass(frozen=True)
class DangerSignRule:
    """One rule from configs/danger_signs.yaml."""

    id: str
    name: str
    group: str
    level: Colour
    knowledge_sentence: str
    source: str
    status: str
    all_of: tuple[str, ...] = ()
    any_of: tuple[str, ...] = ()
    min_age_years: int | None = None
    max_age_years: int | None = None
    requires_pregnant: bool | None = None

    @property
    def required_concepts(self) -> set[str]:
        return set(self.all_of) | set(self.any_of)

    def concepts_satisfied(self, asserted: set[str]) -> bool:
        """Do the asserted concepts meet this rule's symptom conditions?"""
        if self.all_of and not set(self.all_of).issubset(asserted):
            return False
        if self.any_of and not set(self.any_of) & asserted:
            return False
        return bool(self.all_of or self.any_of)

    def demographics_satisfied(self, patient: PatientContext) -> bool:
        """Do age/pregnancy constraints allow this rule to fire?

        An UNKNOWN constraint blocks the rule rather than waving it through.
        MIMIC records have no age at all, so a rule written for children under
        five must not fire on a record where age is simply missing — that would
        be imputing the very thing Hard Rule 7 forbids.
        """
        age_too_low = self.min_age_years is not None and (
            patient.age_years is None or patient.age_years < self.min_age_years
        )
        age_too_high = self.max_age_years is not None and (
            patient.age_years is None or patient.age_years > self.max_age_years
        )
        pregnancy_mismatch = self.requires_pregnant is not None and (
            patient.pregnant is None or bool(patient.pregnant) != self.requires_pregnant
        )
        return not (age_too_low or age_too_high or pregnancy_mismatch)

    def matches(self, asserted: set[str], patient: PatientContext) -> bool:
        return self.concepts_satisfied(asserted) and self.demographics_satisfied(patient)


@dataclass(frozen=True)
class RuleMatch:
    """A rule that fired, and the concepts that fired it."""

    rule: DangerSignRule
    matched_concepts: tuple[str, ...]

    @property
    def level(self) -> Colour:
        return self.rule.level

    @property
    def sentence(self) -> str:
        return " ".join(self.rule.knowledge_sentence.split())


def load_rules(path: Path | None = None) -> list[DangerSignRule]:
    """Read danger-sign rules from YAML."""
    raw: dict[str, Any] = yaml.safe_load((path or DEFAULT_RULES).read_text(encoding="utf-8"))
    rules: list[DangerSignRule] = []
    for entry in raw["rules"]:
        conditions = entry.get("conditions", {})
        rules.append(
            DangerSignRule(
                id=entry["id"],
                name=entry["name"],
                group=entry.get("group", "ungrouped"),
                level=Colour(entry["level"]),
                knowledge_sentence=entry["knowledge_sentence"],
                source=entry.get("source", "TODO"),
                status=entry.get("status", "draft_needs_clinician_signoff"),
                all_of=tuple(conditions.get("all_of", ())),
                any_of=tuple(conditions.get("any_of", ())),
                min_age_years=conditions.get("min_age_years"),
                max_age_years=conditions.get("max_age_years"),
                requires_pregnant=conditions.get("requires_pregnant"),
            )
        )
    return rules


def asserted_concept_ids(concepts: list[AssertedConcept]) -> set[str]:
    """The gate: only ASSERTED concepts are eligible to fire a rule."""
    return {c.concept_id for c in concepts if c.is_asserted}


def match_rules(
    concepts: list[AssertedConcept],
    patient: PatientContext | None = None,
    rules: list[DangerSignRule] | None = None,
) -> list[RuleMatch]:
    """Return every matching rule, most severe first.

    Order is deterministic — severity, then rule id — because the knowledge
    sentences are concatenated into the model's input in this order, and the
    input must be byte-identical across runs.
    """
    patient = patient or PatientContext()
    available = rules if rules is not None else default_rules()
    asserted = asserted_concept_ids(concepts)

    matches = [
        RuleMatch(
            rule=rule,
            matched_concepts=tuple(sorted(rule.required_concepts & asserted)),
        )
        for rule in available
        if rule.matches(asserted, patient)
    ]
    return sorted(matches, key=lambda m: (-rank(m.level), m.rule.id))


def knowledge_sentences(matches: list[RuleMatch]) -> list[str]:
    """The sentences for the knowledge prompt, deduplicated, order preserved."""
    seen: list[str] = []
    for match in matches:
        sentence = match.sentence
        if sentence not in seen:
            seen.append(sentence)
    return seen


def highest_level(matches: list[RuleMatch]) -> Colour | None:
    """Most severe level among matched rules, or None if nothing matched."""
    if not matches:
        return None
    return max((m.level for m in matches), key=rank)


@lru_cache(maxsize=1)
def default_rules() -> list[DangerSignRule]:
    return load_rules()
