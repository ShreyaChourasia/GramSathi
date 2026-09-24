"""Convert between `PatientRecord` objects and flat tables on disk.

Parquet needs a flat schema, so nested `vitals` is flattened to `vitals_*`
columns and re-nested on read. The round trip must be lossless — in particular
a missing vital must come back as None, never as NaN or 0.0, or Hard Rule 7
would be quietly broken by the storage layer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from gramsaathi.core.labels import Colour
from gramsaathi.data.schema import ArrivalMode, LabelScale, PatientRecord, Sex, Vitals

_VITALS_PREFIX = "vitals_"


def record_to_row(record: PatientRecord) -> dict[str, Any]:
    """Flatten one record into a single table row."""
    row: dict[str, Any] = {
        "record_id": record.record_id,
        "patient_id": record.patient_id,
        "source_dataset": record.source_dataset,
        "free_text": record.free_text,
        "age_years": record.age_years,
        "sex": record.sex.value if record.sex else None,
        "pregnant": record.pregnant,
        "arrival_mode": record.arrival_mode.value,
        "narrator_relation": record.narrator_relation,
        "label_scale": record.label_scale.value if record.label_scale else None,
        "label_level": record.label_level,
        "colour": record.colour.value if record.colour else None,
    }
    row.update({f"{_VITALS_PREFIX}{k}": v for k, v in record.vitals.model_dump().items()})
    return row


def _cell(row: pd.Series, key: str) -> Any:
    """Read a cell, mapping pandas' NaN/NaT/NA back to a real None."""
    value = row.get(key)
    return None if value is None or pd.isna(value) else value


def row_to_record(row: pd.Series) -> PatientRecord:
    """Rebuild a record from a table row, restoring None for every missing field."""
    vitals = Vitals(
        **{
            field: (None if (v := _cell(row, f"{_VITALS_PREFIX}{field}")) is None else float(v))
            for field in Vitals.model_fields
        }
    )
    age = _cell(row, "age_years")
    pregnant = _cell(row, "pregnant")
    level = _cell(row, "label_level")
    scale = _cell(row, "label_scale")
    colour = _cell(row, "colour")
    sex = _cell(row, "sex")

    return PatientRecord(
        record_id=str(row["record_id"]),
        patient_id=str(row["patient_id"]),
        source_dataset=str(row["source_dataset"]),
        free_text=str(row["free_text"]),
        age_years=None if age is None else int(age),
        sex=None if sex is None else Sex(sex),
        pregnant=None if pregnant is None else bool(pregnant),
        arrival_mode=ArrivalMode(_cell(row, "arrival_mode") or ArrivalMode.UNKNOWN.value),
        narrator_relation=str(_cell(row, "narrator_relation") or "self"),
        vitals=vitals,
        label_scale=None if scale is None else LabelScale(scale),
        label_level=None if level is None else int(level),
        colour=None if colour is None else Colour(colour),
    )


def records_to_frame(records: list[PatientRecord]) -> pd.DataFrame:
    return pd.DataFrame([record_to_row(r) for r in records])


def frame_to_records(df: pd.DataFrame) -> list[PatientRecord]:
    return [row_to_record(row) for _, row in df.iterrows()]


def write_parquet(records: list[PatientRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    records_to_frame(records).to_parquet(path, index=False)
    return path


def read_parquet(path: Path) -> list[PatientRecord]:
    return frame_to_records(pd.read_parquet(path))
