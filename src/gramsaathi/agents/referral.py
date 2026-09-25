"""Where to send the patient, and how to get there.

**This is the only place resource state is allowed** (Hard Rule 5). Bed counts,
opening hours, distance, whether a facility stocks antivenom — none of it may
touch the screening model, because how sick someone is cannot depend on how
busy the hospital is. The colour is decided first, and only then does this agent
answer the separate question of where to go.

Deterministic by default. The tools (distance, capability filter) are plain
functions, and the LLM is used only to phrase the result. If Ollama is down the
answer is identical minus the phrasing, because choosing a hospital in an
emergency is not something to leave to a language model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from gramsaathi.core.labels import Colour

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FACILITIES = REPO_ROOT / "configs" / "facilities_sample.yaml"

EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class Facility:
    """One place a patient could be sent."""

    id: str
    name: str
    type: str
    lat: float
    lon: float
    open_24x7: bool
    hours: str
    phone: str
    capabilities: tuple[str, ...]

    def can(self, capability: str | None) -> bool:
        return capability is None or capability in self.capabilities


@dataclass(frozen=True)
class ReferralResult:
    """Where to go, why, and what to say. Includes the tool calls, for the audit log."""

    level: Colour
    call_number: str
    instruction_en: str
    instruction_hi: str
    facility: Facility | None
    distance_km: float | None
    required_capability: str | None
    alternatives: tuple[Facility, ...] = field(default_factory=tuple)
    tool_calls: tuple[str, ...] = field(default_factory=tuple)
    fallback: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)
    data_warning: str = ""


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres.

    Straight-line, not road distance. In hill and forest districts those differ
    a lot, and in monsoon a road may not exist at all — so every result carries
    a note saying so rather than implying a travel time we cannot compute.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def load_facilities(path: Path | None = None) -> tuple[list[Facility], dict[str, Any]]:
    raw = yaml.safe_load((path or DEFAULT_FACILITIES).read_text(encoding="utf-8"))
    facilities = [
        Facility(
            id=entry["id"],
            name=entry["name"],
            type=entry["type"],
            lat=float(entry["lat"]),
            lon=float(entry["lon"]),
            open_24x7=bool(entry["open_24x7"]),
            hours=entry.get("hours", ""),
            phone=entry.get("phone", ""),
            capabilities=tuple(entry.get("capabilities", ())),
        )
        for entry in raw["facilities"]
    ]
    return facilities, raw


def required_capability(
    matched_rules: list[str], config: dict[str, Any], pregnant: bool | None = None
) -> str | None:
    """What the destination must be able to do, given which rules fired.

    Reads from config rather than hard-coding, because which rule implies which
    capability is a clinical judgement (CR-007) — snakebite needs antivenom, and
    a facility without it is the wrong destination however close it is.
    """
    rules_config = config.get("capability_rules", {})
    if pregnant and "pregnancy" in rules_config:
        return rules_config["pregnancy"]
    joined = " ".join(matched_rules).upper()
    if "DS-030" in joined:
        return rules_config.get("snakebite")
    if "DS-031" in joined:
        return rules_config.get("poisoning")
    return None


def find_nearest(
    facilities: list[Facility],
    lat: float,
    lon: float,
    capability: str | None = None,
    require_24x7: bool = False,
) -> list[tuple[Facility, float]]:
    """Facilities that can do the job, nearest first."""
    eligible = [
        (facility, haversine_km(lat, lon, facility.lat, facility.lon))
        for facility in facilities
        if facility.can(capability) and (facility.open_24x7 or not require_24x7)
    ]
    return sorted(eligible, key=lambda pair: (pair[1], pair[0].id))


def refer(
    level: Colour,
    matched_rules: list[str],
    lat: float | None = None,
    lon: float | None = None,
    pregnant: bool | None = None,
    facilities_path: Path | None = None,
    max_tool_calls: int = 6,
) -> ReferralResult:
    """Decide where to send the patient. Deterministic; needs no LLM.

    A RED always calls 108 first. Choosing a hospital takes time, and time is
    the thing a RED patient does not have — the ambulance service can redirect
    en route, an ASHA worker comparing facilities on a phone cannot.
    """
    facilities, config = load_facilities(facilities_path)
    actions = config.get("actions", {})
    action = actions.get(level.value, {})
    tool_calls: list[str] = ["load_facilities"]
    notes: list[str] = []

    data_warning = ""
    if str(config.get("status", "")).startswith("FAKE"):
        data_warning = (
            "SAMPLE FACILITY DATA — these places do not exist. Replace with a "
            "verified district list before any field use."
        )

    capability = required_capability(matched_rules, config, pregnant)
    tool_calls.append("required_capability")

    facility: Facility | None = None
    distance: float | None = None
    alternatives: tuple[Facility, ...] = ()

    if lat is not None and lon is not None and len(tool_calls) < max_tool_calls:
        matches = find_nearest(
            facilities, lat, lon, capability, require_24x7=bool(action.get("require_24x7"))
        )
        tool_calls.append("find_nearest")

        if not matches and capability is not None:
            # Fall back to any 24x7 facility rather than returning nothing —
            # but say clearly that it may not have what is needed.
            matches = find_nearest(facilities, lat, lon, None, require_24x7=True)
            tool_calls.append("find_nearest_without_capability")
            notes.append(
                f"no facility in the list offers '{capability}'; showing the nearest "
                "24x7 facility instead — call ahead before travelling"
            )

        if matches:
            facility, distance = matches[0]
            alternatives = tuple(f for f, _ in matches[1:3])
        else:
            notes.append("no facility matched; use the 108 service to find one")
    else:
        notes.append("no location given, so no facility could be suggested")

    if capability == "antivenom" and facility is not None:
        notes.append("call ahead and confirm antivenom is in stock before travelling")

    notes.append("distances are straight-line, not by road")

    return ReferralResult(
        level=level,
        call_number=action.get("call", ""),
        instruction_en=action.get("en", ""),
        instruction_hi=action.get("hi", ""),
        facility=facility,
        distance_km=distance,
        required_capability=capability,
        alternatives=alternatives,
        tool_calls=tuple(tool_calls),
        fallback=False,
        notes=tuple(notes),
        data_warning=data_warning,
    )


@lru_cache(maxsize=1)
def default_facilities() -> tuple[list[Facility], dict[str, Any]]:
    return load_facilities()
