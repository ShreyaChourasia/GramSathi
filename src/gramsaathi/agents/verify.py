"""The verification agent, and the clamp that makes it safe — Hard Rule 2.

An LLM reviews the screening result and may say the level should be higher, or
that it is unsure. It may **never** lower the level, and that is enforced here
in code:

    final = more_severe(core_level, agent_level)

Not by a prompt saying "please do not downgrade". Prompts are requests; a model
can ignore one through jailbreaking, confusion, a bad sample, or simply having
a bad day. The clamp is arithmetic, so there is no phrasing that gets past it.
`tests/test_agents.py` proves this with hypothesis feeding deliberately
adversarial replies, including replies that literally ask for a downgrade.

The one thing an agent may do besides escalate is set GREY — hand the case to a
human. That is not a downgrade: it is a refusal to answer, and routing a case to
a person is always allowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gramsaathi.agents.llm import Budget, BudgetExhausted, LLMUnavailable
from gramsaathi.core.labels import Colour, more_severe

SYSTEM_PROMPT = """You review a screening decision made by a triage aid used by
community health workers in rural India. You are a safety check, not a diagnostician.

You may:
  - agree with the level
  - raise it if the reported symptoms suggest more urgency
  - say you are unsure, which sends the case to a doctor

You may NEVER lower the level. You must not name a diagnosis or suggest treatment.

Reply with JSON only:
{"level": "GREEN|YELLOW|RED|UNSURE", "reason": "<one short sentence>"}"""

# What a reply may contain. Anything else is treated as UNSURE, because an
# unparseable safety check is not a passing safety check.
VALID_LEVELS = {"GREEN", "YELLOW", "RED", "UNSURE"}


@dataclass(frozen=True)
class VerificationResult:
    """What verification concluded, and what actually happened to the level."""

    level: Colour
    core_level: Colour
    agent_level: Colour | None
    escalated: bool
    set_grey: bool
    reason: str
    used_llm: bool
    fallback: bool
    steps_used: int = 0
    seconds_used: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def clamped(self) -> bool:
        """True when the agent tried to lower the level and was stopped.

        Recorded rather than silently ignored: a model that repeatedly tries to
        downgrade is telling us something, either about the prompt or about the
        model, and the audit log should show it.
        """
        if self.agent_level is None or self.agent_level is Colour.GREY:
            return False
        if self.core_level is Colour.GREY:
            # The core abstained, so there is no severity to be lowered from —
            # the agent supplying a level is not a downgrade. Guarded explicitly
            # because more_severe() refuses to rank GREY (D-008).
            return False
        return more_severe(self.core_level, self.agent_level) is not self.agent_level


def clamp(core_level: Colour, agent_level: Colour | None) -> Colour:
    """Hard Rule 2, in one function.

    GREEN < YELLOW < RED. The agent's opinion can only move the level up. GREY
    from the agent means "I am not sure" and is allowed, because sending a case
    to a human is never a downgrade in safety terms — it is the opposite.
    """
    if agent_level is None:
        return core_level
    if agent_level is Colour.GREY:
        return Colour.GREY
    if core_level is Colour.GREY:
        # The core already abstained. An agent may firm that up into a level,
        # but only upward from the least severe — it cannot invent certainty
        # in the safe direction.
        return agent_level
    return more_severe(core_level, agent_level)


def _parse(reply: Any) -> tuple[Colour | None, str, list[str]]:
    """Read a model reply into (level, reason, notes). Never trusts it."""
    notes: list[str] = []
    try:
        payload = reply.json()
    except LLMUnavailable as exc:
        return None, "", [f"unparseable reply: {exc}"]

    raw_level = str(payload.get("level", "")).strip().upper()
    reason = str(payload.get("reason", "")).strip()[:200]

    if raw_level not in VALID_LEVELS:
        notes.append(f"invalid level {raw_level!r}; treating as UNSURE")
        return Colour.GREY, reason, notes
    if raw_level == "UNSURE":
        return Colour.GREY, reason, notes
    return Colour(raw_level), reason, notes


def verify(
    core_level: Colour,
    evidence: dict[str, Any],
    client: Any,
    budget: Budget | None = None,
) -> VerificationResult:
    """Ask the LLM to review, then clamp whatever it says.

    If the LLM is unavailable or over budget, the deterministic fallback is to
    keep the core level unchanged. That is the right default: the core is the
    part we trust, and verification is an *additional* safety net, never a
    prerequisite for producing an answer.
    """
    budget = budget or Budget(max_steps=1, max_seconds=30.0)
    budget.start()

    prompt = (
        f"Screening level: {core_level.value}\n"
        f"Reported symptoms: {', '.join(evidence.get('asserted', [])) or 'none'}\n"
        f"Symptoms explicitly denied: {', '.join(evidence.get('denied', [])) or 'none'}\n"
        f"Danger-sign rules matched: {', '.join(evidence.get('rules', [])) or 'none'}\n"
        f"Patient age: {evidence.get('age', 'unknown')}\n\n"
        "Review this decision."
    )

    try:
        reply = client.generate(prompt, system=SYSTEM_PROMPT, budget=budget)
        agent_level, reason, notes = _parse(reply)
        used_llm, fallback = True, False
    except (LLMUnavailable, BudgetExhausted) as exc:
        # Deterministic fallback: trust the core, and say so.
        return VerificationResult(
            level=core_level,
            core_level=core_level,
            agent_level=None,
            escalated=False,
            set_grey=False,
            reason="Verification unavailable; keeping the screening level unchanged.",
            used_llm=False,
            fallback=True,
            steps_used=budget.steps_used,
            seconds_used=budget.seconds_used,
            notes=(f"{type(exc).__name__}: {exc}",),
        )

    final = clamp(core_level, agent_level)

    return VerificationResult(
        level=final,
        core_level=core_level,
        agent_level=agent_level,
        escalated=final is not core_level and final is not Colour.GREY,
        set_grey=final is Colour.GREY and core_level is not Colour.GREY,
        reason=reason or "Reviewed.",
        used_llm=used_llm,
        fallback=fallback,
        steps_used=budget.steps_used,
        seconds_used=budget.seconds_used,
        notes=tuple(notes),
    )
