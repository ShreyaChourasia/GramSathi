"""Append-only step log — Hard Rule 4.

Every agent step is written to a JSONL file: what ran, what it produced, how
much budget it used, and whether a fallback fired. One JSON object per line, so
the log survives a crash mid-write and can be read with `tail` on a phone.

This is not debug logging. If a screening decision is ever questioned — by a
clinician, an ethics committee, or a family — this file is the account of what
the system did and why. It records the *decisions*, never the raw patient text,
so a log can be shared without disclosing patient data.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG = REPO_ROOT / "logs" / "audit.jsonl"

_LOCK = threading.Lock()


@dataclass(frozen=True)
class AuditStep:
    """One thing an agent did."""

    session_id: str
    agent: str
    action: str
    outcome: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    used_llm: bool = False
    fallback: bool = False
    steps_used: int = 0
    seconds_used: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)

    def as_line(self) -> str:
        return json.dumps(asdict(self), default=str, ensure_ascii=False)


class AuditLog:
    """Appends steps to a JSONL file. Never raises into the caller.

    A failure to log must not break a screening session — an ASHA worker with a
    patient in front of them should not lose the answer because a disk is full.
    Failures are surfaced on `write_errors` instead, so they are visible without
    being fatal.
    """

    def __init__(self, path: Path | None = None, echo: bool = False) -> None:
        self.path = Path(path) if path is not None else DEFAULT_LOG
        self.echo = echo
        self.steps: list[AuditStep] = []
        self.write_errors: list[str] = []

    def record(self, step: AuditStep) -> AuditStep:
        self.steps.append(step)
        if self.echo:
            print(f"  [audit] {step.agent}.{step.action} -> {step.outcome}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Append mode plus a lock: concurrent sessions must not interleave
            # halfway through a line and corrupt each other's entries.
            with _LOCK, self.path.open("a", encoding="utf-8") as handle:
                handle.write(step.as_line() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            self.write_errors.append(f"{type(exc).__name__}: {exc}")
        return step

    def log(
        self,
        session_id: str,
        agent: str,
        action: str,
        outcome: str,
        **detail: Any,
    ) -> AuditStep:
        """Convenience wrapper. Budget and fallback fields are pulled out of detail."""
        return self.record(
            AuditStep(
                session_id=session_id,
                agent=agent,
                action=action,
                outcome=outcome,
                used_llm=bool(detail.pop("used_llm", False)),
                fallback=bool(detail.pop("fallback", False)),
                steps_used=int(detail.pop("steps_used", 0)),
                seconds_used=float(detail.pop("seconds_used", 0.0)),
                detail=detail,
            )
        )

    def for_session(self, session_id: str) -> list[AuditStep]:
        return [s for s in self.steps if s.session_id == session_id]

    def read_all(self) -> list[dict[str, Any]]:
        """Read the log back from disk, skipping any truncated final line."""
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a partial line from an interrupted write
        return entries
