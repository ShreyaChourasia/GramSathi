"""Ollama client with budgets, timeouts and typed failures.

Every call here can fail, and failure is expected rather than exceptional: the
phone may be offline, the laptop asleep, the model not pulled. So failure is a
*typed* error that callers catch to run a deterministic fallback (Hard Rule 4),
never an exception that escapes and kills a screening session.

LOCAL ONLY. Ollama runs on localhost, so nothing leaves the machine. That is
what makes this usable alongside credentialed MIMIC data, where sending a
patient record to a hosted API would breach the data use agreement.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"


class LLMUnavailable(RuntimeError):
    """Ollama could not be reached, or the model is missing.

    Typed so callers can distinguish "the LLM is down" (run the fallback) from
    a genuine bug in our own code (which should surface loudly).
    """


class BudgetExhausted(RuntimeError):
    """The agent ran out of steps or seconds. Hard Rule 4."""


@dataclass
class Budget:
    """A hard limit on how much an agent may do.

    Both limits matter for different reasons. `max_steps` stops a loop; the
    wall-clock limit stops a single very slow generation from leaving an ASHA
    worker staring at a spinner while a patient waits.
    """

    max_steps: int = 3
    max_seconds: float = 90.0
    _started: float = field(default_factory=time.monotonic, init=False)
    _steps: int = field(default=0, init=False)

    def start(self) -> None:
        self._started = time.monotonic()
        self._steps = 0

    @property
    def steps_used(self) -> int:
        return self._steps

    @property
    def seconds_used(self) -> float:
        return time.monotonic() - self._started

    @property
    def exhausted(self) -> bool:
        return self._steps >= self.max_steps or self.seconds_used >= self.max_seconds

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.seconds_used)

    def consume(self) -> None:
        """Record one step, raising if that exceeds the budget."""
        if self.exhausted:
            raise BudgetExhausted(
                f"budget spent: {self._steps}/{self.max_steps} steps, "
                f"{self.seconds_used:.1f}/{self.max_seconds:.1f}s"
            )
        self._steps += 1


@dataclass(frozen=True)
class LLMResponse:
    """One model reply, with the timing needed for the audit log."""

    text: str
    model: str
    seconds: float
    raw: dict[str, Any] = field(default_factory=dict)

    def json(self) -> dict[str, Any]:
        """Parse the reply as JSON, tolerating the usual model noise.

        Models wrap JSON in prose or fences however firmly you ask them not to.
        This digs the object out rather than failing the whole agent — but a
        reply with no object at all raises, and the caller falls back.
        """
        text = self.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1] if "```" in text[3:] else text[3:]
            text = text.removeprefix("json").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise LLMUnavailable(f"no JSON object in reply: {self.text[:120]!r}") from None
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise LLMUnavailable(f"unparseable JSON: {exc}") from exc


class OllamaClient:
    """Talks to a local Ollama server. Never raises anything but LLMUnavailable."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: float = 30.0,
        retries: int = 1,
    ) -> None:
        self.model = model
        self.host = host
        self.timeout = timeout
        self.retries = retries
        self._client: Any = None

    def _ensure_client(self) -> Any:
        """Import and construct lazily, so importing this module never dials out."""
        if self._client is None:
            try:
                import ollama
            except ImportError as exc:  # pragma: no cover - dependency is declared
                raise LLMUnavailable(f"ollama package not installed: {exc}") from exc
            self._client = ollama.Client(host=self.host, timeout=self.timeout)
        return self._client

    def available(self) -> bool:
        """Is the server up with our model pulled? Never raises."""
        try:
            listed = self._ensure_client().list()
        except Exception:  # noqa: BLE001 - any failure means unavailable
            return False
        names = {
            getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
            for m in getattr(listed, "models", None) or listed.get("models", [])
        }
        return any(name and name.startswith(self.model.split(":")[0]) for name in names)

    def generate(
        self,
        prompt: str,
        system: str = "",
        budget: Budget | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """One completion. `temperature=0` because a triage aid must not improvise.

        Retries once on a transient failure, then gives up — a retry loop that
        keeps trying is just a slower way to miss the budget.
        """
        if budget is not None:
            budget.consume()

        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            started = time.monotonic()
            try:
                client = self._ensure_client()
                reply = client.chat(
                    model=self.model,
                    messages=messages,
                    options={"temperature": temperature},
                )
                content = (
                    reply["message"]["content"]
                    if isinstance(reply, dict)
                    else reply.message.content
                )
                return LLMResponse(
                    text=content,
                    model=self.model,
                    seconds=time.monotonic() - started,
                )
            except Exception as exc:  # noqa: BLE001 - normalise everything to our type
                last_error = exc
                if attempt < self.retries:
                    time.sleep(0.2)

        raise LLMUnavailable(f"Ollama unreachable at {self.host}: {last_error}") from last_error


class ScriptedClient:
    """A fake LLM for tests: returns queued replies in order.

    Lets the whole agent layer be tested — including adversarial replies like
    "downgrade this to GREEN" — without a running model. The clamp tests in
    particular depend on being able to feed deliberately malicious output.
    """

    def __init__(self, replies: list[str] | None = None, fail: bool = False) -> None:
        self.replies = list(replies or [])
        self.fail = fail
        self.calls: list[str] = []

    def available(self) -> bool:
        return not self.fail

    def generate(
        self,
        prompt: str,
        system: str = "",
        budget: Budget | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if budget is not None:
            budget.consume()
        self.calls.append(prompt)
        if self.fail:
            raise LLMUnavailable("scripted failure")
        if not self.replies:
            raise LLMUnavailable("scripted client ran out of replies")
        return LLMResponse(text=self.replies.pop(0), model="scripted", seconds=0.0)
