"""The path out of triage for self-harm content — Hard Rule 9.

Three properties make this different from everything else in the system, and
each is deliberate:

1. **It produces no colour.** A person in crisis is not a triage category.
   Returning RED would push an ASHA worker toward an ambulance when what is
   needed is a human staying with them.
2. **It is deterministic.** No LLM decides whether someone gets a crisis
   response. A model that is down, slow or wrong would fail silently, and this
   is the one path where silent failure is least acceptable.
3. **It runs first.** Before concepts, before the model, before rules — so no
   amount of downstream failure can skip it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "safeguarding.yaml"


@dataclass(frozen=True)
class SafeguardingResult:
    """The outcome of the self-harm check.

    `triggered` is the only field callers must branch on. When it is True the
    session must stop and show `actions` — there is no colour to fall back to.
    """

    triggered: bool
    matched_triggers: tuple[str, ...] = ()
    language: str = ""
    headline_en: str = ""
    headline_hi: str = ""
    actions: tuple[dict[str, str], ...] = ()
    helplines: tuple[dict[str, str], ...] = ()

    @property
    def requires_human(self) -> bool:
        """Always True when triggered. Nothing here is closed by software."""
        return self.triggered


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


class SafeguardingCheck:
    """Substring matching against a broad trigger list.

    Substring rather than token matching because these phrases arrive inside
    ordinary sentences and across spellings, and because the cost asymmetry is
    extreme: a false positive costs a conversation, a false negative can cost a
    life. Broad and blunt is the right shape here.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_config()
        self._triggers: list[tuple[str, str]] = [
            (phrase.lower(), language)
            for language, phrases in self.config.get("triggers", {}).items()
            for phrase in phrases
        ]

    def check(self, text: str) -> SafeguardingResult:
        """Return a triggered result if the text contains any crisis phrase."""
        lowered = text.lower()
        matched = [(phrase, language) for phrase, language in self._triggers if phrase in lowered]

        if not matched:
            return SafeguardingResult(triggered=False)

        response = self.config.get("response", {})
        return SafeguardingResult(
            triggered=True,
            matched_triggers=tuple(phrase for phrase, _ in matched),
            language=matched[0][1],
            headline_en=response.get("headline_en", ""),
            headline_hi=response.get("headline_hi", ""),
            actions=tuple(response.get("actions", ())),
            helplines=tuple(self.config.get("helplines", ())),
        )


@lru_cache(maxsize=1)
def default_check() -> SafeguardingCheck:
    return SafeguardingCheck()
