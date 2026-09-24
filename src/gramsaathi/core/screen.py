"""`screen()` — text in, colour and evidence out. The deterministic core.

The order of operations is fixed and matters:

    1. build the prompt       (patient info + knowledge, per the config switch)
    2. model                  -> logits
    3. calibrate              -> probabilities, GREY if unsure
    4. danger-sign override   -> escalate only, never lower
    5. assemble the evidence

Step 4 comes after step 3 on purpose. The override exists to catch what the
model missed, so it must be able to rescue a case the model was unsure about:
a GREY that a RED rule matched becomes RED. Running the override first and then
abstaining would let uncertainty erase a danger sign, which is exactly backwards.

**The model is injected, not loaded here.** `Predictor` is a protocol, and the
concrete implementation lives in `gramsaathi.model`. `from_pretrained` reaches
the network on a cache miss, and a screening decision must never do that — so
`tests/test_architecture.py` fails the build if anything in `core/` calls it.

Determinism: same record, same config, same weights -> byte-identical result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from gramsaathi.core.assertion import AssertedConcept, AssertionEngine, PatientContext
from gramsaathi.core.calibrate import PROBABILITY_COLUMNS, Calibration
from gramsaathi.core.knowledge import RuleMatch, knowledge_sentences, match_rules
from gramsaathi.core.labels import Colour
from gramsaathi.core.override import OverrideResult, apply_override
from gramsaathi.data.prompts import build_full_prompt
from gramsaathi.data.schema import PatientRecord

KnowledgeSource = Literal["none", "vitals", "danger_signs"]


@runtime_checkable
class Predictor(Protocol):
    """Anything that turns prompts into logits over (GREEN, YELLOW, RED).

    Deliberately tiny. It is the seam between the deterministic core and the
    torch/transformers code, and keeping it this small is what lets the core
    stay free of model-loading imports.
    """

    def predict_logits(self, prompts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class ScreeningResult:
    """One screening decision and everything needed to defend it.

    Every field exists so a CHO reviewing a GREY case, or a clinician auditing a
    RED, can see exactly what the system saw and why it said what it said.
    """

    level: Colour
    model_level: Colour
    probabilities: dict[str, float]
    confidence: float
    abstained: bool

    concepts: tuple[AssertedConcept, ...]
    matched_rules: tuple[str, ...]
    knowledge_sentences: tuple[str, ...]
    override: OverrideResult
    prompt: str
    knowledge_source: KnowledgeSource
    reason: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def asserted_concepts(self) -> tuple[str, ...]:
        return tuple(c.concept_id for c in self.concepts if c.is_asserted)

    @property
    def denied_concepts(self) -> tuple[str, ...]:
        """Symptoms the family explicitly denied — visible, not discarded.

        A reviewer needs to distinguish "we never heard about fever" from "they
        told us there is no fever". Those are different clinical pictures.
        """
        return tuple(c.concept_id for c in self.concepts if not c.is_asserted)


def _plain_reason(
    level: Colour,
    matches: list[RuleMatch],
    abstained: bool,
    concepts: list[AssertedConcept],
) -> str:
    """One short sentence a non-specialist can read.

    No diagnosis and no treatment advice (Hard Rule 10) — it says what was heard
    and what the system decided, never what is wrong with the patient.
    """
    asserted = [c.concept_id.replace("_", " ") for c in concepts if c.is_asserted]
    heard = ", ".join(asserted) if asserted else "no specific danger signs"

    if abstained:
        return (
            f"The system is not confident enough to give a colour for this case "
            f"(heard: {heard}). A doctor or CHO should review it now."
        )
    if matches:
        rules = ", ".join(m.rule.id for m in matches if m.level is level)
        return (
            f"Reported: {heard}. This matches danger-sign rule(s) {rules}, "
            f"so the level is {level.value}."
        )
    return f"Reported: {heard}. No danger-sign rule matched; the level is {level.value}."


def screen(
    record: PatientRecord,
    predictor: Predictor,
    calibration: Calibration,
    *,
    patient: PatientContext | None = None,
    knowledge_source: KnowledgeSource = "danger_signs",
    engine: AssertionEngine | None = None,
) -> ScreeningResult:
    """Screen one record. Deterministic given the same model and config.

    `knowledge_source` is the RQ1/RQ2 ablation switch:
      * `none`          — patient information only
      * `vitals`        — plus measured vitals (KUTS's approach; empty in a village)
      * `danger_signs`  — plus our guideline sentences from asserted symptoms
    """
    engine = engine or AssertionEngine()
    patient = patient or PatientContext(
        relation=record.narrator_relation,
        age_years=record.age_years,
        sex=record.sex.value if record.sex else None,
        pregnant=record.pregnant,
    )

    # --- 1. concepts, assertion, rules ---------------------------------
    concepts = engine.analyse(record.free_text, patient)
    matches = match_rules(concepts, patient)
    sentences = knowledge_sentences(matches)

    # --- 2. prompt, per the ablation switch ----------------------------
    prompt = build_full_prompt(
        record,
        use_vitals=(knowledge_source == "vitals"),
        knowledge_sentences=sentences if knowledge_source == "danger_signs" else (),
    )

    # --- 3. model, then calibration ------------------------------------
    logits = np.asarray(predictor.predict_logits([prompt]), dtype=float)
    if logits.shape != (1, len(PROBABILITY_COLUMNS)):
        raise ValueError(
            f"predictor returned shape {logits.shape}, expected (1, {len(PROBABILITY_COLUMNS)})"
        )

    colours, probabilities = calibration.decide(logits)
    calibrated = probabilities[0]
    model_colour = colours[0]
    abstained = model_colour is Colour.GREY

    # --- 4. danger-sign override (escalate only) -----------------------
    # An abstention has no severity to escalate from, so the override is applied
    # to the model's *underlying* best guess. A GREY that a RED rule matched
    # becomes RED: uncertainty must never be able to bury a danger sign.
    underlying = PROBABILITY_COLUMNS[int(np.argmax(calibrated))]
    override = apply_override(underlying, matches)

    final = Colour.GREY if abstained and not override.applied else override.level

    notes: list[str] = []
    if abstained and override.applied:
        notes.append(
            f"model abstained (confidence {calibrated.max():.2f} < "
            f"{calibration.grey_threshold:.2f}) but danger-sign rule(s) "
            f"{', '.join(override.triggered_by)} forced {final.value}"
        )
    if not calibration.target_met:
        notes.append("calibration did not reach its target RED sensitivity")
    notes.extend(calibration.notes)

    return ScreeningResult(
        level=final,
        model_level=model_colour,
        probabilities={
            colour.value: float(calibrated[i]) for i, colour in enumerate(PROBABILITY_COLUMNS)
        },
        confidence=float(calibrated.max()),
        abstained=final is Colour.GREY,
        concepts=tuple(concepts),
        matched_rules=tuple(m.rule.id for m in matches),
        knowledge_sentences=tuple(sentences),
        override=override,
        prompt=prompt,
        knowledge_source=knowledge_source,
        reason=_plain_reason(final, matches, final is Colour.GREY, concepts),
        notes=tuple(notes),
    )
