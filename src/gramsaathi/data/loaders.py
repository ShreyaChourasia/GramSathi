"""Load each source dataset into a list of `PatientRecord`.

One function per dataset. Each is responsible for that dataset's quirks —
encodings, separators, unit conventions, junk values — so that everything
downstream only ever deals with the common schema.

Nothing here imputes. If a source does not record a field, the field is None.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from gramsaathi.core.labels import Colour
from gramsaathi.data.schema import (
    ArrivalMode,
    LabelScale,
    PatientRecord,
    Sex,
    Vitals,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COLOUR_MAPPING = REPO_ROOT / "configs" / "colour_mapping.yaml"


# --------------------------------------------------------------------------
# colour mapping
# --------------------------------------------------------------------------


def load_colour_mapping(scale: LabelScale, config_path: Path | None = None) -> dict[int, Colour]:
    """Read the draft scale-to-colour mapping from configs/colour_mapping.yaml.

    Read from config rather than hard-coded because it is a *clinical* decision
    (CR-001 / CR-002) that a clinician will change. See docs/CLINICAL_REVIEW.md.
    """
    path = config_path or DEFAULT_COLOUR_MAPPING
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw[scale.value.lower()]
    return {int(level): Colour(name) for level, name in block["mapping"].items()}


def _to_colour(level: Any, mapping: dict[int, Colour]) -> tuple[int | None, Colour | None]:
    """Map a raw label cell to (level, colour). Unusable values become (None, None)."""
    value = pd.to_numeric(level, errors="coerce")
    if pd.isna(value):
        return None, None
    as_int = int(value)
    return (as_int, mapping[as_int]) if as_int in mapping else (None, None)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _find_one(root: Path, stem: str) -> Path:
    """Find `<stem>.csv` or `<stem>.csv.gz` anywhere under root.

    PhysioNet archives vary in nesting depth and in whether they ship gzipped,
    and the same loader must work for the demo and the full dataset.
    """
    for pattern in (f"**/{stem}.csv.gz", f"**/{stem}.csv"):
        matches = sorted(root.rglob(pattern))
        if matches:
            if len(matches) > 1:
                logger.warning("multiple %s files under %s; using %s", stem, root, matches[0])
            return matches[0]
    raise FileNotFoundError(f"no {stem}.csv or {stem}.csv.gz found under {root}")


def _num(row: pd.Series, column: str) -> float | None:
    """Read a numeric cell, turning anything non-numeric or absent into None.

    Both datasets put non-numeric text in vitals columns ("could not measure",
    "denies", blanks). Coercing to NaN and then to None means such a value is
    *missing*, never a silently invented number (Hard Rule 7).
    """
    if column not in row.index:
        return None
    value = pd.to_numeric(row[column], errors="coerce")
    return None if pd.isna(value) else float(value)


def _plausible(value: float | None, low: float, high: float, field: str) -> float | None:
    """Drop physiologically impossible values rather than train on them.

    This discards, never repairs. A heart rate of 0 or 900 is a recording error,
    and dropping it leaves the field missing — which the prompt then omits.
    """
    if value is None:
        return None
    if low <= value <= high:
        return value
    logger.debug("dropping implausible %s=%s (expected %s-%s)", field, value, low, high)
    return None


def _clean_vitals(
    *,
    temperature_c: float | None = None,
    heart_rate: float | None = None,
    resp_rate: float | None = None,
    spo2: float | None = None,
    sbp: float | None = None,
    dbp: float | None = None,
    pain_score: float | None = None,
) -> Vitals:
    """Apply plausibility ranges. Ranges are deliberately wide — we are removing
    impossible values, not narrowing to 'normal'. An abnormal vital is the signal."""
    return Vitals(
        temperature_c=_plausible(temperature_c, 25.0, 45.0, "temperature_c"),
        heart_rate=_plausible(heart_rate, 20.0, 250.0, "heart_rate"),
        resp_rate=_plausible(resp_rate, 4.0, 80.0, "resp_rate"),
        spo2=_plausible(spo2, 40.0, 100.0, "spo2"),
        sbp=_plausible(sbp, 40.0, 300.0, "sbp"),
        dbp=_plausible(dbp, 20.0, 200.0, "dbp"),
        pain_score=_plausible(pain_score, 0.0, 10.0, "pain_score"),
    )


# Below this value a body temperature can only be Celsius; above it, only
# Fahrenheit. The two physiological ranges do not overlap: a plausible Celsius
# body temperature is roughly 25-45 C, whose Fahrenheit equivalent is 77-113 F.
# Any real reading therefore falls unambiguously on one side of 50.
_CELSIUS_FAHRENHEIT_BOUNDARY = 50.0


def _normalise_temperature(value: float | None) -> float | None:
    """Return a Celsius temperature, whichever unit the source recorded it in.

    MIMIC-IV-ED documents `triage.temperature` as Fahrenheit, but the column is
    mixed in practice: the demo contains one Celsius reading among 195
    Fahrenheit ones. Converting blindly turns 36.5 C into 2.5 C, which then
    looks implausible and is silently dropped — so a blanket conversion quietly
    deletes exactly the Celsius-recorded rows, including any febrile ones.

    Deciding per value rather than per column is safe here because the two
    plausible ranges do not overlap (see the boundary constant above).
    """
    if value is None:
        return None
    if value < _CELSIUS_FAHRENHEIT_BOUNDARY:
        return round(value, 1)  # already Celsius
    return round((value - 32.0) * 5.0 / 9.0, 1)


# --------------------------------------------------------------------------
# MIMIC-IV-ED
# --------------------------------------------------------------------------

_MIMIC_ARRIVAL = {
    "AMBULANCE": ArrivalMode.AMBULANCE,
    "WALK IN": ArrivalMode.WALK_IN,
    "HELICOPTER": ArrivalMode.AMBULANCE,
    "OTHER": ArrivalMode.OTHER,
    "UNKNOWN": ArrivalMode.UNKNOWN,
}

_MIMIC_SEX = {"F": Sex.FEMALE, "M": Sex.MALE}


def load_mimic_ed(root: Path | str, source_name: str | None = None) -> list[PatientRecord]:
    """Load MIMIC-IV-ED from `triage` + `edstays`. Works for demo and full data.

    NOTE ON AGE: MIMIC-IV-ED has no age column. Age lives in the MIMIC-IV
    `patients` table (`anchor_age`), which the ED module does not ship. Every
    record from this source therefore has `age_years=None` — omitted, not
    guessed. This matters because several danger-sign rules are age-conditional.

    NOTE ON TEMPERATURE: MIMIC-IV-ED records `triage.temperature` in Fahrenheit
    and we convert to Celsius. `scripts/build_dataset.py` prints the median
    temperature so this is verifiable at a glance: it should land near 37 C.
    """
    root = Path(root)
    source = source_name or root.name

    triage = pd.read_csv(_find_one(root, "triage"), low_memory=False)
    stays = pd.read_csv(_find_one(root, "edstays"), low_memory=False)

    stay_cols = [c for c in ("stay_id", "gender", "arrival_transport") if c in stays.columns]
    df = triage.merge(stays[stay_cols], on="stay_id", how="left", suffixes=("", "_stay"))

    mapping = load_colour_mapping(LabelScale.ESI)
    records: list[PatientRecord] = []
    skipped_blank = 0

    for _, row in df.iterrows():
        text = str(row.get("chiefcomplaint") or "").strip()
        if not text or text.lower() == "nan":
            skipped_blank += 1
            continue

        level, colour = _to_colour(row.get("acuity"), mapping)

        records.append(
            PatientRecord(
                record_id=f"{source}:{row['stay_id']}",
                patient_id=f"{source}:{row['subject_id']}",
                source_dataset=source,
                free_text=text,
                age_years=None,  # see docstring — not available in the ED module
                sex=_MIMIC_SEX.get(str(row.get("gender", "")).strip().upper()),
                pregnant=None,
                arrival_mode=_MIMIC_ARRIVAL.get(
                    str(row.get("arrival_transport", "")).strip().upper(),
                    ArrivalMode.UNKNOWN,
                ),
                vitals=_clean_vitals(
                    temperature_c=_normalise_temperature(_num(row, "temperature")),
                    heart_rate=_num(row, "heartrate"),
                    resp_rate=_num(row, "resprate"),
                    spo2=_num(row, "o2sat"),
                    sbp=_num(row, "sbp"),
                    dbp=_num(row, "dbp"),
                    pain_score=_num(row, "pain"),
                ),
                label_scale=LabelScale.ESI,
                label_level=level,
                colour=colour,
            )
        )

    if skipped_blank:
        logger.info("skipped %d MIMIC rows with no chief complaint", skipped_blank)
    return records


# --------------------------------------------------------------------------
# KTAS
# --------------------------------------------------------------------------

# The Kaggle KTAS file encodes sex numerically. The column meanings are not
# documented in the download, so this is a guess we must not bake in silently.
# source: TODO - confirm against the dataset's paper before using `sex` as a
# model feature or in any sex-conditional danger-sign rule.
_KTAS_SEX = {1: Sex.FEMALE, 2: Sex.MALE}

_KTAS_ARRIVAL_IS_AMBULANCE = {2, 3}  # source: TODO - unconfirmed encoding


def load_ktas(
    path: Path | str,
    source_name: str = "ktas",
    *,
    trust_sex_encoding: bool = False,
) -> list[PatientRecord]:
    """Load the Kaggle "Emergency Service - Triage Application" KTAS dataset.

    Two quirks handled here: the file is semicolon-separated and cp1254 encoded
    (Turkish Windows codepage), so the default `read_csv` mangles it.

    `trust_sex_encoding` defaults to False: the numeric sex encoding is not
    documented in the download, so by default we record `sex=None` rather than
    risk a systematically inverted field. Set it True only once the encoding is
    confirmed — see the `source: TODO` note above `_KTAS_SEX`.
    """
    path = Path(path)
    df = pd.read_csv(path, sep=";", encoding="cp1254", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    mapping = load_colour_mapping(LabelScale.KTAS)
    records: list[PatientRecord] = []
    skipped_blank = 0

    for position, (_, row) in enumerate(df.iterrows()):
        text = str(row.get("Chief_complain") or "").strip()
        if not text or text.lower() == "nan":
            skipped_blank += 1
            continue

        level, colour = _to_colour(row.get("KTAS_expert"), mapping)

        age = _num(row, "Age")
        arrival_raw = _num(row, "Arrival mode")
        sex_raw = _num(row, "Sex")

        # Each KTAS row is one anonymous encounter with no person identifier, so
        # the record is its own patient. Grouping by row is the conservative
        # choice: it cannot leak a patient across splits, it can only fail to
        # group two encounters that were in fact the same person.
        rid = f"{source_name}:{position}"

        records.append(
            PatientRecord(
                record_id=rid,
                patient_id=rid,
                source_dataset=source_name,
                free_text=text,
                age_years=int(age) if age is not None and 0 <= age <= 120 else None,
                sex=(_KTAS_SEX.get(int(sex_raw)) if trust_sex_encoding and sex_raw else None),
                pregnant=None,
                arrival_mode=(
                    ArrivalMode.AMBULANCE
                    if arrival_raw is not None and int(arrival_raw) in _KTAS_ARRIVAL_IS_AMBULANCE
                    else ArrivalMode.UNKNOWN
                ),
                vitals=_clean_vitals(
                    temperature_c=_normalise_temperature(_num(row, "BT")),  # KTAS records C
                    heart_rate=_num(row, "HR"),
                    resp_rate=_num(row, "RR"),
                    spo2=_num(row, "Saturation"),
                    sbp=_num(row, "SBP"),
                    dbp=_num(row, "DBP"),
                    pain_score=_num(row, "NRS_pain"),
                ),
                label_scale=LabelScale.KTAS,
                label_level=level,
                colour=colour,
            )
        )

    if skipped_blank:
        logger.info("skipped %d KTAS rows with no chief complaint", skipped_blank)
    return records


# --------------------------------------------------------------------------


def summarise(records: Iterable[PatientRecord]) -> dict[str, Any]:
    """Aggregate counts only — safe to print for any dataset, credentialed or not.

    Deliberately returns no row-level content so it can be used on full MIMIC
    without breaching the data use agreement.
    """
    records = list(records)
    by_colour: dict[str, int] = {}
    by_source: dict[str, int] = {}
    vitals_present = 0

    for r in records:
        key = r.colour.value if r.colour else "UNLABELLED"
        by_colour[key] = by_colour.get(key, 0) + 1
        by_source[r.source_dataset] = by_source.get(r.source_dataset, 0) + 1
        if not r.vitals.is_empty:
            vitals_present += 1

    return {
        "n_records": len(records),
        "n_patients": len({r.patient_id for r in records}),
        "by_colour": dict(sorted(by_colour.items())),
        "by_source": dict(sorted(by_source.items())),
        "with_any_vitals": vitals_present,
    }
