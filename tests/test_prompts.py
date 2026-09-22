"""Prompt builder: omission, determinism and the RQ1 ablation being clean."""

from __future__ import annotations

import pytest

from gramsaathi.data.prompts import build_full_prompt, build_patient_prompt, format_vitals
from gramsaathi.data.schema import ArrivalMode, PatientRecord, Sex, Vitals

FULL_VITALS = Vitals(
    temperature_c=38.5, heart_rate=110, resp_rate=24, spo2=91, sbp=100, dbp=60, pain_score=7
)


def make_record(**overrides) -> PatientRecord:
    base = {
        "record_id": "r1",
        "patient_id": "p1",
        "source_dataset": "test",
        "free_text": "chest pain",
    }
    return PatientRecord(**{**base, **overrides})


# --- Hard Rule 7: omit, never impute -------------------------------------


def test_missing_fields_are_omitted_entirely() -> None:
    prompt = build_patient_prompt(make_record(), use_vitals=True)

    assert "chest pain" in prompt
    for banned in ("None", "nan", "unknown", "Unknown", "N/A", "missing", "Patient:"):
        assert banned not in prompt, f"{banned!r} leaked into the prompt"


def test_only_measured_vitals_appear() -> None:
    partial = Vitals(heart_rate=110, spo2=91)
    prompt = build_patient_prompt(make_record(vitals=partial), use_vitals=True)

    assert "heart rate 110" in prompt
    assert "oxygen saturation 91" in prompt
    assert "temperature" not in prompt
    assert "blood pressure" not in prompt


def test_empty_vitals_produce_no_vitals_line() -> None:
    prompt = build_patient_prompt(make_record(vitals=Vitals()), use_vitals=True)
    assert "Vital signs" not in prompt


# --- RQ1 ablation must be clean ------------------------------------------


def test_with_and_without_vitals_differ_only_by_the_vitals_line() -> None:
    """The heart of RQ1: if the two arms differed anywhere else, an accuracy gap
    could not be attributed to vitals."""
    record = make_record(
        age_years=58, sex=Sex.MALE, arrival_mode=ArrivalMode.AMBULANCE, vitals=FULL_VITALS
    )

    with_vitals = build_patient_prompt(record, use_vitals=True).splitlines()
    without = build_patient_prompt(record, use_vitals=False).splitlines()

    removed = [line for line in with_vitals if line not in without]
    assert len(removed) == 1
    assert removed[0].startswith("Vital signs:")
    assert [line for line in with_vitals if not line.startswith("Vital signs:")] == without


def test_no_vitals_recorded_makes_the_ablation_a_no_op() -> None:
    """The village case: with no instruments, both arms are identical."""
    record = make_record(age_years=40, vitals=Vitals())
    assert build_patient_prompt(record, use_vitals=True) == build_patient_prompt(
        record, use_vitals=False
    )


# --- determinism ----------------------------------------------------------


def test_prompt_is_byte_identical_across_calls() -> None:
    record = make_record(age_years=58, sex=Sex.FEMALE, pregnant=True, vitals=FULL_VITALS)
    prompts = {build_full_prompt(record, use_vitals=True, knowledge_sentences=["a", "b"])}
    for _ in range(20):
        prompts.add(build_full_prompt(record, use_vitals=True, knowledge_sentences=["a", "b"]))
    assert len(prompts) == 1


def test_vitals_order_is_fixed_regardless_of_construction_order() -> None:
    a = Vitals(spo2=91, temperature_c=38.5, heart_rate=110)
    b = Vitals(heart_rate=110, spo2=91, temperature_c=38.5)
    assert format_vitals(a) == format_vitals(b)
    assert format_vitals(a).startswith("temperature")


# --- knowledge prompt -----------------------------------------------------


def test_no_knowledge_sentences_means_no_guidance_block() -> None:
    """An empty rule match must produce nothing, not a filler sentence."""
    prompt = build_full_prompt(make_record(), knowledge_sentences=[])
    assert "Clinical guidance" not in prompt


def test_knowledge_sentences_keep_caller_order() -> None:
    """core/knowledge.py sorts most-severe-first; the builder must not resort."""
    prompt = build_full_prompt(make_record(), knowledge_sentences=["most severe", "less severe"])
    assert prompt.index("most severe") < prompt.index("less severe")


# --- schema guards --------------------------------------------------------


def test_blank_free_text_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        make_record(free_text="   ")


def test_grey_is_not_accepted_as_a_label() -> None:
    from gramsaathi.core.labels import Colour

    with pytest.raises(ValueError, match="abstention"):
        make_record(colour=Colour.GREY)
