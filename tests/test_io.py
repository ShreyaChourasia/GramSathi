"""Parquet round trip must be lossless — especially for missing fields."""

from __future__ import annotations

from pathlib import Path

from gramsaathi.core.labels import Colour
from gramsaathi.data.io import read_parquet, write_parquet
from gramsaathi.data.prompts import build_patient_prompt
from gramsaathi.data.schema import ArrivalMode, LabelScale, PatientRecord, Sex, Vitals

RICH = PatientRecord(
    record_id="r1",
    patient_id="p1",
    source_dataset="test",
    free_text="seene mein dard",
    age_years=58,
    sex=Sex.MALE,
    pregnant=False,
    arrival_mode=ArrivalMode.AMBULANCE,
    vitals=Vitals(temperature_c=38.5, heart_rate=110, spo2=91),
    label_scale=LabelScale.ESI,
    label_level=2,
    colour=Colour.RED,
)

SPARSE = PatientRecord(
    record_id="r2",
    patient_id="p2",
    source_dataset="test",
    free_text="bukhar nahi hai",
)


def test_round_trip_preserves_everything(tmp_path: Path) -> None:
    path = write_parquet([RICH, SPARSE], tmp_path / "x.parquet")
    assert read_parquet(path) == [RICH, SPARSE]


def test_missing_vitals_return_as_none_not_nan(tmp_path: Path) -> None:
    """If parquet handed back NaN, the prompt builder would print 'temperature nan'."""
    path = write_parquet([RICH, SPARSE], tmp_path / "x.parquet")
    back = {r.record_id: r for r in read_parquet(path)}

    assert back["r1"].vitals.resp_rate is None
    assert back["r2"].vitals.is_empty
    assert back["r2"].age_years is None
    assert back["r2"].sex is None
    assert back["r2"].colour is None


def test_prompts_are_identical_before_and_after_a_round_trip(tmp_path: Path) -> None:
    """The property that actually matters: storage must not change model input."""
    path = write_parquet([RICH, SPARSE], tmp_path / "x.parquet")
    back = read_parquet(path)

    for original, restored in zip([RICH, SPARSE], back, strict=True):
        for use_vitals in (True, False):
            assert build_patient_prompt(original, use_vitals) == build_patient_prompt(
                restored, use_vitals
            )
            assert "nan" not in build_patient_prompt(restored, use_vitals).lower()
