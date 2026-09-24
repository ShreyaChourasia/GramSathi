"""The one record format every dataset is loaded into.

MIMIC-IV-ED, KTAS and (later) ASHA field data all have different columns. They
are all converted into `PatientRecord` so that everything downstream — prompts,
splits, the screening core, metrics — sees a single shape.

Hard Rule 7 is baked into the types: every field the source might not have is
`Optional` and defaults to `None`. There is no "unknown" sentinel value and no
imputation anywhere. A missing temperature is `None`, and the prompt builder
simply does not mention temperature.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gramsaathi.core.labels import Colour


class Sex(StrEnum):
    """Recorded sex. `OTHER` covers anything the source records that is neither."""

    FEMALE = "female"
    MALE = "male"
    OTHER = "other"


class LabelScale(StrEnum):
    """Which published triage scale a record's label came from."""

    ESI = "ESI"
    KTAS = "KTAS"


class ArrivalMode(StrEnum):
    """How the patient reached care. Coarse on purpose — sources disagree in detail."""

    AMBULANCE = "ambulance"
    WALK_IN = "walk_in"
    OTHER = "other"
    UNKNOWN = "unknown"


class Vitals(BaseModel):
    """Measured vital signs. Every field optional — villages have no instruments.

    This model exists mainly so the RQ1 ablation is a clean switch: the
    "with vitals" arm serialises this block into the prompt, the "without
    vitals" arm omits it entirely.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature_c: float | None = Field(default=None, description="Body temperature, Celsius")
    heart_rate: float | None = Field(default=None, description="Beats per minute")
    resp_rate: float | None = Field(default=None, description="Breaths per minute")
    spo2: float | None = Field(default=None, description="Oxygen saturation, percent")
    sbp: float | None = Field(default=None, description="Systolic blood pressure, mmHg")
    dbp: float | None = Field(default=None, description="Diastolic blood pressure, mmHg")
    pain_score: float | None = Field(default=None, description="Self-reported pain, 0-10")

    @property
    def is_empty(self) -> bool:
        """True when no vital sign was recorded at all — the village case."""
        return all(value is None for value in self.model_dump().values())

    def present(self) -> dict[str, float]:
        """Only the vitals that were actually measured, in declaration order.

        Declaration order matters: prompts must be byte-identical across runs,
        so nothing downstream may iterate a set or an unordered dict.
        """
        return {k: v for k, v in self.model_dump().items() if v is not None}


class PatientRecord(BaseModel):
    """One screening encounter, from any source.

    `record_id` identifies the encounter; `patient_id` identifies the person.
    They differ because one patient can have several encounters, and splits must
    group on the *person* so the same patient never lands in two splits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str = Field(description="Unique per encounter")
    patient_id: str = Field(description="Unique per person; splits group on this")
    source_dataset: str = Field(description="e.g. 'mimic-iv-ed-demo', 'ktas'")

    free_text: str = Field(description="Chief complaint / what the caller said")

    age_years: int | None = None
    sex: Sex | None = None
    pregnant: bool | None = None
    arrival_mode: ArrivalMode = ArrivalMode.UNKNOWN

    # Who the patient is, RELATIVE TO WHOEVER IS SPEAKING. "self" when the
    # patient describes their own symptoms; "father" when a son describes his
    # father's. It comes from the intake form, not from the text, because the
    # text cannot reliably tell us — and without it "Papa ke seene mein dard
    # hai" is read as someone else's symptom and silently discarded. See the
    # experiencer gotcha in CLAUDE.md and core/assertion.py.
    narrator_relation: str = "self"

    vitals: Vitals = Field(default_factory=Vitals)

    label_scale: LabelScale | None = None
    label_level: int | None = Field(default=None, ge=1, le=5, description="Scale level 1-5")
    colour: Colour | None = Field(default=None, description="label_level mapped via config")

    @field_validator("free_text")
    @classmethod
    def _free_text_must_not_be_blank(cls, v: str) -> str:
        """A record with no text has nothing to screen — reject it at load time."""
        if not v.strip():
            raise ValueError("free_text is empty; drop the record instead of keeping a blank")
        return v.strip()

    @field_validator("colour")
    @classmethod
    def _colour_must_be_a_severity(cls, v: Colour | None) -> Colour | None:
        """GREY is an abstention the system produces, never a dataset label."""
        if v is not None and not v.is_severity:
            raise ValueError("GREY is not a label; it is produced by abstention (Phase 4)")
        return v

    @property
    def is_labelled(self) -> bool:
        return self.colour is not None
