"""Triage colours and their severity ordering.

This lives in the core, not in `data/`, because the ordering below is what Hard
Rule 2's clamp (`final = max(core, agent)`) and Hard Rule 3's escalate-only
override are both defined in terms of. It must be deterministic and importable
without any model, config or network.
"""

from __future__ import annotations

from enum import StrEnum


class Colour(StrEnum):
    """The four outputs the system can produce.

    GREEN, YELLOW and RED are ordered by severity. GREY is *not* on that scale —
    it means "the system is unsure and abstains", which is a different kind of
    answer, not a severity between two others. Comparison operators therefore
    refuse to rank GREY at all rather than silently guessing.
    """

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"
    GREY = "GREY"

    @property
    def is_severity(self) -> bool:
        """True for the three ranked colours, False for GREY."""
        return self is not Colour.GREY


# Severity ranks. GREY is deliberately absent — see the class docstring.
_RANK: dict[Colour, int] = {Colour.GREEN: 0, Colour.YELLOW: 1, Colour.RED: 2}

# Ordered most severe first. Used wherever we need a deterministic output order.
SEVERITY_ORDER: tuple[Colour, ...] = (Colour.RED, Colour.YELLOW, Colour.GREEN)


def rank(colour: Colour) -> int:
    """Return the severity rank of a ranked colour (GREEN=0 < YELLOW=1 < RED=2).

    Raises on GREY, because asking "how severe is GREY" is a bug, not a question
    with an answer.
    """
    try:
        return _RANK[colour]
    except KeyError:
        raise ValueError(
            f"{colour.value} has no severity rank — it means the system abstained. "
            "Handle abstention explicitly instead of ordering it."
        ) from None


def more_severe(a: Colour, b: Colour) -> Colour:
    """Return whichever of two ranked colours is more severe.

    This is the primitive behind Hard Rule 2 (agents may escalate, never lower)
    and Hard Rule 3 (red-flag overrides escalate only). Both are enforced by
    calling this in code, never by asking a model to behave.
    """
    return a if rank(a) >= rank(b) else b
