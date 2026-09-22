"""Turn a `PatientRecord` into the text the encoder reads.

Follows KUTS's two-part shape: a *patient information prompt* describing who and
what, followed by a *knowledge prompt* carrying clinical guidance. KUTS builds
its knowledge prompt from measured vitals; villages have none, so from Phase 3
we build ours from danger signs instead. This module handles the patient half
and leaves a slot for the knowledge half.

Two rules are enforced here rather than trusted:

* **Hard Rule 7 — missing fields are omitted, never imputed.** No "temperature:
  unknown", no default value. The line simply does not appear.
* **Determinism.** Field order is fixed by `_FIELD_ORDER`, never by dict
  iteration over user data, so the same record always produces identical bytes.
"""

from __future__ import annotations

from collections.abc import Sequence

from gramsaathi.data.schema import ArrivalMode, PatientRecord, Vitals

# Fixed output order for vitals. Changing this changes every prompt, so it is a
# single explicit list rather than whatever order a dict happens to have.
_FIELD_ORDER: tuple[tuple[str, str, str], ...] = (
    ("temperature_c", "temperature", "C"),
    ("heart_rate", "heart rate", "bpm"),
    ("resp_rate", "respiratory rate", "breaths/min"),
    ("spo2", "oxygen saturation", "%"),
    ("sbp", "systolic blood pressure", "mmHg"),
    ("dbp", "diastolic blood pressure", "mmHg"),
    ("pain_score", "pain score", "/10"),
)

_ARRIVAL_PHRASE: dict[ArrivalMode, str] = {
    ArrivalMode.AMBULANCE: "arrived by ambulance",
    ArrivalMode.WALK_IN: "walked in",
    ArrivalMode.OTHER: "arrived by other means",
}


def _format_number(value: float) -> str:
    """Render 37.0 as '37' and 37.5 as '37.5' — stable across platforms."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def format_vitals(vitals: Vitals) -> str:
    """Render measured vitals in fixed order. Empty string if none were measured."""
    parts = [
        f"{label} {_format_number(value)} {unit}".strip()
        for field, label, unit in _FIELD_ORDER
        if (value := getattr(vitals, field)) is not None
    ]
    return ", ".join(parts)


def build_patient_prompt(record: PatientRecord, use_vitals: bool) -> str:
    """Build the patient information prompt.

    `use_vitals` is the RQ1 ablation switch. With it False the output is exactly
    the same string minus the vitals line — nothing else changes — so any
    accuracy difference between the two arms is attributable to vitals alone.
    """
    lines: list[str] = []

    demographics: list[str] = []
    if record.age_years is not None:
        demographics.append(f"{record.age_years} year old")
    if record.sex is not None:
        demographics.append(record.sex.value)
    if record.pregnant:
        demographics.append("pregnant")
    if demographics:
        lines.append(f"Patient: {' '.join(demographics)}.")

    lines.append(f"Reported problem: {record.free_text}")

    if (phrase := _ARRIVAL_PHRASE.get(record.arrival_mode)) is not None:
        lines.append(f"Arrival: {phrase}.")

    if use_vitals and (formatted := format_vitals(record.vitals)):
        lines.append(f"Vital signs: {formatted}.")

    return "\n".join(lines)


def build_knowledge_prompt(sentences: Sequence[str]) -> str:
    """Render knowledge sentences, most severe first (the caller decides order).

    In Phase 3 the caller is `core/knowledge.py`, which emits a sentence only
    for a danger-sign rule matched by an **asserted** concept. Empty input gives
    an empty string, which is the honest representation of "no rule fired" —
    never a filler sentence.
    """
    return "\n".join(f"- {s}" for s in sentences)


def build_full_prompt(
    record: PatientRecord,
    use_vitals: bool = False,
    knowledge_sentences: Sequence[str] = (),
) -> str:
    """Patient prompt plus knowledge prompt — the complete encoder input.

    The `knowledge:` config switch of RQ1/RQ2 selects what the caller passes in:
    `none` -> (), `vitals` -> use_vitals=True, `danger_signs` -> sentences from
    the Phase 3 rule matcher.
    """
    blocks = [build_patient_prompt(record, use_vitals=use_vitals)]
    if knowledge := build_knowledge_prompt(knowledge_sentences):
        blocks.append("Clinical guidance:\n" + knowledge)
    return "\n\n".join(blocks)
