"""Escalate-only red-flag override — Hard Rule 3.

A deterministic danger-sign rule may RAISE a screening level. It may never
lower one. That asymmetry is the whole point: the rules encode "this pattern is
dangerous", which is evidence for more urgency and never evidence for less.

Stated as its own tiny module rather than a line inside `screen()` so the rule
has one place to live, one set of tests, and no chance of being reimplemented
slightly differently somewhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

from gramsaathi.core.knowledge import RuleMatch
from gramsaathi.core.labels import Colour, more_severe


@dataclass(frozen=True)
class OverrideResult:
    """What the override did, and why — the audit trail for one decision."""

    level: Colour
    model_level: Colour
    applied: bool
    triggered_by: tuple[str, ...] = ()

    @property
    def explanation(self) -> str:
        if not self.applied:
            return f"No danger-sign rule raised the level above {self.model_level.value}."
        rules = ", ".join(self.triggered_by)
        return (
            f"Raised from {self.model_level.value} to {self.level.value} "
            f"by danger-sign rule(s): {rules}."
        )


def apply_override(model_level: Colour, matches: list[RuleMatch]) -> OverrideResult:
    """Raise `model_level` to the most severe matched rule level, never lower it.

    GREY is rejected outright. An abstention is not a severity, so there is
    nothing to escalate from — the caller must decide what abstention means
    before reaching here, rather than having this function guess.
    """
    if model_level is Colour.GREY:
        raise ValueError(
            "apply_override received GREY. Abstention is not a point on the severity "
            "scale; resolve it before applying danger-sign overrides."
        )

    if not matches:
        return OverrideResult(level=model_level, model_level=model_level, applied=False)

    final = model_level
    for match in matches:
        final = more_severe(final, match.level)

    applied = final is not model_level
    return OverrideResult(
        level=final,
        model_level=model_level,
        applied=applied,
        # Only the rules that actually reached the final level are credited —
        # listing a YELLOW rule as the cause of a RED would be misleading in
        # the audit log.
        triggered_by=tuple(m.rule.id for m in matches if m.level is final) if applied else (),
    )
