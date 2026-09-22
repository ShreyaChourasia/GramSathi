"""Loader tests using tiny synthetic CSV fixtures.

These fixtures exercise file-format handling (separators, encodings, junk
values, unit conversion). They are NOT an evaluation set — no metric is ever
computed from them — so they do not fall under the "no synthetic data in test
sets" rule in CLAUDE.md.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from gramsaathi.core.labels import Colour
from gramsaathi.data.loaders import load_colour_mapping, load_ktas, load_mimic_ed, summarise
from gramsaathi.data.schema import ArrivalMode, LabelScale, Sex

# --- colour mapping -------------------------------------------------------


def test_colour_mapping_matches_the_draft_config() -> None:
    esi = load_colour_mapping(LabelScale.ESI)
    assert esi == {1: Colour.RED, 2: Colour.RED, 3: Colour.YELLOW, 4: Colour.GREEN, 5: Colour.GREEN}
    assert load_colour_mapping(LabelScale.KTAS)[1] is Colour.RED


# --- MIMIC-IV-ED ----------------------------------------------------------


def write_mimic(root: Path, *, gzipped: bool = False, nested: bool = False) -> Path:
    target = root / "ed" / "2.2" if nested else root
    target.mkdir(parents=True, exist_ok=True)

    triage = (
        "subject_id,stay_id,temperature,heartrate,resprate,o2sat,sbp,dbp,pain,acuity,"
        "chiefcomplaint\n"
        # 98.6 F == 37.0 C
        "1,100,98.6,80,16,98,120,80,3,3,Chest pain\n"
        # same patient, second stay
        "1,101,101.3,110,24,91,100,60,8,2,Shortness of breath\n"
        # non-numeric pain, missing temperature, unusable acuity
        "2,102,,95,18,,130,85,denies,,Headache\n"
        # implausible heart rate must be dropped, not kept
        "3,103,98.6,900,18,97,118,76,2,5,Sore throat\n"
        # blank complaint -> row skipped
        "4,104,98.6,70,14,99,110,70,0,4,\n"
    )
    stays = (
        "subject_id,stay_id,gender,arrival_transport\n"
        "1,100,M,WALK IN\n"
        "1,101,M,AMBULANCE\n"
        "2,102,F,UNKNOWN\n"
        "3,103,F,OTHER\n"
        "4,104,M,WALK IN\n"
    )

    if gzipped:
        for name, text in (("triage", triage), ("edstays", stays)):
            with gzip.open(target / f"{name}.csv.gz", "wt", encoding="utf-8") as fh:
                fh.write(text)
    else:
        (target / "triage.csv").write_text(triage, encoding="utf-8")
        (target / "edstays.csv").write_text(stays, encoding="utf-8")
    return root


def test_mimic_loads_and_maps_labels(tmp_path: Path) -> None:
    records = load_mimic_ed(write_mimic(tmp_path), source_name="demo")

    assert len(records) == 4  # the blank-complaint row is skipped
    by_id = {r.record_id: r for r in records}

    acute = by_id["demo:101"]
    assert acute.label_level == 2
    assert acute.colour is Colour.RED
    assert acute.arrival_mode is ArrivalMode.AMBULANCE
    assert acute.sex is Sex.MALE


def test_mimic_temperature_is_converted_from_fahrenheit(tmp_path: Path) -> None:
    records = load_mimic_ed(write_mimic(tmp_path), source_name="demo")
    assert {r.record_id: r for r in records}["demo:100"].vitals.temperature_c == pytest.approx(37.0)


def test_mimic_has_no_age(tmp_path: Path) -> None:
    """Age lives in the MIMIC-IV patients table, which the ED module omits.
    It must stay None rather than being guessed."""
    assert all(r.age_years is None for r in load_mimic_ed(write_mimic(tmp_path)))


def test_mimic_junk_values_become_missing_not_zero(tmp_path: Path) -> None:
    by_id = {r.record_id: r for r in load_mimic_ed(write_mimic(tmp_path), source_name="demo")}

    headache = by_id["demo:102"]
    assert headache.vitals.pain_score is None  # "denies" is not 0
    assert headache.vitals.temperature_c is None
    assert headache.colour is None  # unusable acuity -> unlabelled, not guessed

    assert by_id["demo:103"].vitals.heart_rate is None  # 900 bpm dropped
    assert by_id["demo:103"].vitals.resp_rate == 18  # neighbours survive


def test_mimic_groups_stays_under_one_patient(tmp_path: Path) -> None:
    records = load_mimic_ed(write_mimic(tmp_path), source_name="demo")
    assert len({r.patient_id for r in records}) == 3
    assert len([r for r in records if r.patient_id == "demo:1"]) == 2


@pytest.mark.parametrize(("gzipped", "nested"), [(True, False), (False, True), (True, True)])
def test_mimic_finds_gzipped_and_nested_files(tmp_path: Path, gzipped: bool, nested: bool) -> None:
    """Same loader must work for the demo and the full archive, which nest differently."""
    assert len(load_mimic_ed(write_mimic(tmp_path, gzipped=gzipped, nested=nested))) == 4


def test_mimic_missing_directory_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="triage"):
        load_mimic_ed(tmp_path / "nothing-here")


# --- KTAS -----------------------------------------------------------------


def write_ktas(path: Path) -> Path:
    """Semicolon-separated, cp1254-encoded, with the non-numeric vitals codes."""
    rows = [
        "Sex;Age;Arrival mode;Chief_complain;NRS_pain;SBP;DBP;HR;RR;BT;Saturation;KTAS_expert",
        "1;58;2;Chest discomfort \u015f;7;100;60;110;24;37,0;91;2",  # \u015f is 0xFE in cp1254
        "2;30;1;Sore throat;2;120;80;80;16;36,5;99;5",
        # "could not measure" style codes in vitals
        "1;45;1;Abdominal pain;5;;;could not measure;18;36,8;;3",
        # blank complaint -> skipped
        "2;22;1;;1;118;76;70;14;36,6;98;4",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="cp1254")
    return path


def test_ktas_reads_separator_and_encoding(tmp_path: Path) -> None:
    records = load_ktas(write_ktas(tmp_path / "data.csv"))

    assert len(records) == 3  # blank complaint skipped
    assert records[0].free_text == "Chest discomfort \u015f"
    assert records[0].label_scale is LabelScale.KTAS
    assert records[0].label_level == 2
    assert records[0].colour is Colour.RED
    assert records[1].colour is Colour.GREEN


def test_ktas_default_encoding_would_mangle_the_file(tmp_path: Path) -> None:
    """Why the loader pins sep and encoding: the defaults genuinely fail here.

    The fixture contains U+015F, which cp1254 stores as the single byte 0xFE.
    That byte is not valid UTF-8, so pandas' default read raises outright.
    """
    import pandas as pd

    path = write_ktas(tmp_path / "data.csv")
    with pytest.raises(UnicodeDecodeError):
        pd.read_csv(path, sep=";", encoding="utf-8")

    # And the default comma separator collapses every field into one column.
    wrong_sep = pd.read_csv(path, encoding="cp1254")
    assert wrong_sep.shape[1] == 1

    assert len(load_ktas(path)) == 3  # the loader gets it right


def test_ktas_unmeasurable_vitals_become_none(tmp_path: Path) -> None:
    records = load_ktas(write_ktas(tmp_path / "data.csv"))
    third = records[2]
    assert third.vitals.heart_rate is None  # "could not measure"
    assert third.vitals.sbp is None
    assert third.vitals.spo2 is None
    assert third.vitals.resp_rate == 18  # measured neighbours survive


def test_ktas_sex_is_not_trusted_by_default(tmp_path: Path) -> None:
    """The numeric sex encoding is undocumented in the download; recording None is
    safer than a possibly inverted field. See source: TODO in loaders.py."""
    records = load_ktas(write_ktas(tmp_path / "data.csv"))
    assert all(r.sex is None for r in records)

    trusted = load_ktas(write_ktas(tmp_path / "data.csv"), trust_sex_encoding=True)
    assert trusted[0].sex is Sex.FEMALE


def test_ktas_each_row_is_its_own_patient(tmp_path: Path) -> None:
    """No person identifier exists, so conservative grouping prevents any leak."""
    records = load_ktas(write_ktas(tmp_path / "data.csv"))
    assert len({r.patient_id for r in records}) == len(records)


def test_ktas_ages_load(tmp_path: Path) -> None:
    records = load_ktas(write_ktas(tmp_path / "data.csv"))
    assert [r.age_years for r in records] == [58, 30, 45]


# --- summarise ------------------------------------------------------------


def test_summarise_reports_aggregates_only(tmp_path: Path) -> None:
    """Must be safe to print for credentialed data: counts, never row content."""
    records = load_mimic_ed(write_mimic(tmp_path), source_name="demo")
    report = summarise(records)

    assert report["n_records"] == 4
    assert report["n_patients"] == 3
    assert report["by_colour"]["UNLABELLED"] == 1

    flat = repr(report)
    for phrase in ("Chest pain", "Shortness of breath", "Headache", "Sore throat"):
        assert phrase not in flat


# --- mixed temperature units ----------------------------------------------


def test_temperature_unit_is_decided_per_value() -> None:
    """MIMIC's temperature column is mixed in practice, not uniformly Fahrenheit.

    The demo contains exactly one Celsius reading (36.5) among 195 Fahrenheit
    ones. A blanket conversion turns it into 2.5 C, which then looks implausible
    and is silently dropped — so blind conversion deletes the Celsius rows.
    """
    from gramsaathi.data.loaders import _normalise_temperature

    assert _normalise_temperature(98.6) == pytest.approx(37.0)  # Fahrenheit
    assert _normalise_temperature(36.5) == pytest.approx(36.5)  # already Celsius
    assert _normalise_temperature(None) is None

    # A Celsius-recorded fever must survive — these are the patients that matter.
    assert _normalise_temperature(38.9) == pytest.approx(38.9)
    assert _normalise_temperature(102.0) == pytest.approx(38.9)


def test_celsius_reading_is_not_lost_by_conversion(tmp_path: Path) -> None:
    """End-to-end: a Celsius row must arrive as a usable vital, not as None."""
    target = tmp_path / "mixed"
    target.mkdir()
    (target / "triage.csv").write_text(
        "subject_id,stay_id,temperature,heartrate,resprate,o2sat,sbp,dbp,pain,acuity,"
        "chiefcomplaint\n"
        "1,1,98.6,80,16,98,120,80,3,3,Fahrenheit row\n"
        "2,2,38.9,80,16,98,120,80,3,2,Celsius fever row\n",
        encoding="utf-8",
    )
    (target / "edstays.csv").write_text(
        "subject_id,stay_id,gender,arrival_transport\n1,1,M,WALK IN\n2,2,F,AMBULANCE\n",
        encoding="utf-8",
    )

    by_id = {r.record_id: r for r in load_mimic_ed(target, source_name="mix")}
    assert by_id["mix:1"].vitals.temperature_c == pytest.approx(37.0)
    assert by_id["mix:2"].vitals.temperature_c == pytest.approx(38.9)
