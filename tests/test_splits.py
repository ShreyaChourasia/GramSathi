"""Splits: no patient leak, reproducibility, and stability as data grows."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gramsaathi.data.schema import PatientRecord
from gramsaathi.data.splits import SplitResult, assert_no_patient_leak, split_by_patient


def records_for(patient_ids: list[str], stays_each: int = 3) -> list[PatientRecord]:
    """Several encounters per patient — the situation a row-level split leaks on."""
    return [
        PatientRecord(
            record_id=f"{pid}-{n}",
            patient_id=pid,
            source_dataset="test",
            free_text=f"complaint {n}",
        )
        for pid in patient_ids
        for n in range(stays_each)
    ]


def test_no_patient_appears_in_two_splits() -> None:
    result = split_by_patient(records_for([f"p{i}" for i in range(300)]))
    assert_no_patient_leak(result)

    sets = [{r.patient_id for r in rs} for rs in result.as_dict().values()]
    assert sum(len(s) for s in sets) == len(set().union(*sets))


def test_all_encounters_of_a_patient_stay_together() -> None:
    result = split_by_patient(records_for([f"p{i}" for i in range(200)], stays_each=4))
    home: dict[str, str] = {}
    for name, records in result.as_dict().items():
        for r in records:
            assert home.setdefault(r.patient_id, name) == name


def test_every_record_lands_somewhere_exactly_once() -> None:
    records = records_for([f"p{i}" for i in range(150)])
    result = split_by_patient(records)
    ids = [r.record_id for rs in result.as_dict().values() for r in rs]
    assert sorted(ids) == sorted(r.record_id for r in records)
    assert len(ids) == len(set(ids))


def test_same_seed_reproduces_the_same_split() -> None:
    records = records_for([f"p{i}" for i in range(200)])
    a, b = split_by_patient(records, seed=42), split_by_patient(records, seed=42)
    assert [r.record_id for r in a.test] == [r.record_id for r in b.test]


def test_different_seeds_give_different_splits() -> None:
    records = records_for([f"p{i}" for i in range(200)])
    a = split_by_patient(records, seed=1)
    b = split_by_patient(records, seed=2)
    assert {r.record_id for r in a.test} != {r.record_id for r in b.test}


def test_input_order_does_not_change_the_result() -> None:
    records = records_for([f"p{i}" for i in range(120)])
    forward = split_by_patient(records)
    backward = split_by_patient(list(reversed(records)))
    assert [r.record_id for r in forward.test] == [r.record_id for r in backward.test]


def test_adding_patients_never_moves_an_existing_one() -> None:
    """Why hashing beats shuffling: when full MIMIC arrives, patients already in
    the test set must stay there, or every earlier evaluation becomes incomparable."""
    original = records_for([f"p{i}" for i in range(100)])
    grown = original + records_for([f"new{i}" for i in range(400)])

    before = split_by_patient(original)
    after = split_by_patient(grown)

    home_after = {r.patient_id: name for name, rs in after.as_dict().items() for r in rs}
    for name, rs in before.as_dict().items():
        for r in rs:
            assert home_after[r.patient_id] == name


def test_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_by_patient(records_for(["p0"]), fractions={"train": 0.5, "val": 0.2, "test": 0.2})


def test_leak_detector_actually_detects_a_leak() -> None:
    """A test for the guard: it must fail on a split we know is bad."""
    shared = records_for(["shared"], stays_each=2)
    bad = SplitResult(train=[shared[0]], val=[shared[1]], test=[])
    with pytest.raises(AssertionError, match="patient leak"):
        assert_no_patient_leak(bad)


@given(
    n_patients=st.integers(min_value=1, max_value=400),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50, deadline=None)
def test_property_no_leak_for_any_size_or_seed(n_patients: int, seed: int) -> None:
    result = split_by_patient(records_for([f"p{i}" for i in range(n_patients)]), seed=seed)
    assert_no_patient_leak(result)
