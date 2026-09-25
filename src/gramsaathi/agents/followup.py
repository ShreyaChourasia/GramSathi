"""Follow-up tasks and what to do when the reply comes back.

A screening is a snapshot. The patient who was GREEN this morning may be RED
tonight, and the single most useful safety net in a low-resource setting is
simply asking again tomorrow.

Four replies are possible, and **"worse" and "did not reach care" both trigger a
re-screen**. The second matters as much as the first: a RED patient who never
made it to a facility is still a RED patient, and a system that only tracked
symptoms would mark that case closed.

The SMS/IVR side is a stub interface. Real delivery is Phase 7+, but the shape
is here so the rest of the system can be built and tested against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Protocol, runtime_checkable

from gramsaathi.core.labels import Colour

# How soon to check back, by colour. A RED that was acted on still gets a same-day
# check, because "called 108" is not the same as "reached care".
FOLLOW_UP_HOURS: dict[Colour, int] = {
    Colour.RED: 6,
    Colour.YELLOW: 24,
    Colour.GREEN: 72,
    Colour.GREY: 12,
}


class Reply(StrEnum):
    """What the family said when asked how the patient is."""

    BETTER = "better"
    SAME = "same"
    WORSE = "worse"
    DID_NOT_REACH_CARE = "did_not_reach_care"
    NO_REPLY = "no_reply"


# Replies that mean "look at this patient again now".
RESCREEN_REPLIES = frozenset({Reply.WORSE, Reply.DID_NOT_REACH_CARE})


@dataclass(frozen=True)
class FollowUpTask:
    """A scheduled check-back."""

    session_id: str
    level: Colour
    due_at: str
    channel: str = "asha_visit"
    message_en: str = ""
    message_hi: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def due_datetime(self) -> datetime:
        return datetime.fromisoformat(self.due_at)


@dataclass(frozen=True)
class FollowUpOutcome:
    """What the reply means for this patient."""

    reply: Reply
    rescreen: bool
    escalate_to_human: bool
    message_en: str
    message_hi: str
    notes: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class MessageChannel(Protocol):
    """How a follow-up reaches the family. Stub for now; real delivery is Phase 7+."""

    def send(self, to: str, message: str) -> bool: ...


class StubChannel:
    """Records messages instead of sending them. Used in tests and demos."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, to: str, message: str) -> bool:
        self.sent.append((to, message))
        return True


def schedule(session_id: str, level: Colour, now: datetime | None = None) -> FollowUpTask:
    """Create the check-back task for a screening result."""
    now = now or datetime.now(UTC)
    hours = FOLLOW_UP_HOURS.get(level, 24)
    return FollowUpTask(
        session_id=session_id,
        level=level,
        due_at=(now + timedelta(hours=hours)).isoformat(timespec="seconds"),
        message_en=f"Check how the patient is. Screening said {level.value}.",
        message_hi=f"मरीज की हालत पूछें। स्क्रीनिंग में {level.value} आया था।",
    )


def process_reply(reply: Reply | str) -> FollowUpOutcome:
    """Decide what a follow-up reply means.

    Deterministic, with no LLM anywhere near it. Whether to look at a patient
    again is not a judgement call we want varying between runs.
    """
    reply = Reply(reply) if not isinstance(reply, Reply) else reply

    if reply is Reply.WORSE:
        return FollowUpOutcome(
            reply=reply,
            rescreen=True,
            escalate_to_human=True,
            message_en="Screen this patient again now, and tell your CHO.",
            message_hi="मरीज की दोबारा जांच करें और अपने CHO को बताएं।",
            notes=("worsening after a screening always re-screens",),
        )

    if reply is Reply.DID_NOT_REACH_CARE:
        return FollowUpOutcome(
            reply=reply,
            rescreen=True,
            escalate_to_human=True,
            message_en=(
                "The patient did not reach care. Screen again and find out what stopped them."
            ),
            message_hi="मरीज इलाज तक नहीं पहुंचा। दोबारा जांच करें और कारण पता करें।",
            notes=("a referred patient who never arrived is still at their original risk",),
        )

    if reply is Reply.NO_REPLY:
        return FollowUpOutcome(
            reply=reply,
            rescreen=False,
            escalate_to_human=True,
            message_en="No reply received. Visit the patient in person.",
            message_hi="कोई जवाब नहीं मिला। मरीज के घर जाकर देखें।",
            notes=("silence is not reassurance",),
        )

    if reply is Reply.SAME:
        return FollowUpOutcome(
            reply=reply,
            rescreen=False,
            escalate_to_human=False,
            message_en="No change. Follow up again, and screen now if anything worsens.",
            message_hi="कोई बदलाव नहीं। फिर फॉलो-अप करें, हालत बिगड़े तो तुरंत जांच करें।",
        )

    return FollowUpOutcome(
        reply=Reply.BETTER,
        rescreen=False,
        escalate_to_human=False,
        message_en="Patient is improving. Close this follow-up.",
        message_hi="मरीज की हालत सुधर रही है। फॉलो-अप बंद करें।",
    )
