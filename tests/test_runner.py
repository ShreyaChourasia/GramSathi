"""Runner: config loading, provenance, the test-split guard and failure handling."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gramsaathi.core.labels import Colour
from gramsaathi.data.io import write_parquet
from gramsaathi.data.schema import PatientRecord
from gramsaathi.eval.runner import (
    ExperimentConfig,
    RunSpec,
    data_note_for,
    git_commit,
    load_split,
    results_to_json,
    run_experiment,
)

G, Y, R = Colour.GREEN, Colour.YELLOW, Colour.RED


def rec(n: int, text: str, colour: Colour | None, source: str = "test") -> PatientRecord:
    return PatientRecord(
        record_id=f"r{n}",
        patient_id=f"p{n}",
        source_dataset=source,
        free_text=text,
        colour=colour,
    )


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    """A miniature processed dataset with all three colours in every split."""
    out = tmp_path / "processed"

    def make(offset: int, n: int) -> list[PatientRecord]:
        records: list[PatientRecord] = []
        for i in range(n):
            records += [
                rec(offset + i * 3, "crushing chest pain breathless", R),
                rec(offset + i * 3 + 1, "fever cough three days", Y),
                rec(offset + i * 3 + 2, "mild sore throat", G),
            ]
        return records

    write_parquet(make(0, 8) + [rec(900, "no label here", None)], out / "train.parquet")
    write_parquet(make(1000, 3), out / "val.parquet")
    write_parquet(make(2000, 3), out / "test.parquet")
    return out


def config_for(processed: Path, split: str = "val") -> ExperimentConfig:
    return ExperimentConfig(
        name="unit_test_experiment",
        runs=[
            RunSpec(name="majority_no_vitals", model="majority", use_vitals=False),
            RunSpec(name="tfidf_no_vitals", model="tfidf_logreg", use_vitals=False),
        ],
        seed=42,
        processed_dir=processed,
        eval_split=split,
    )


# --- config ---------------------------------------------------------------


def test_config_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "exp.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "demo",
                "seed": 7,
                "eval_split": "val",
                "runs": [{"name": "a", "model": "majority", "use_vitals": True}],
            }
        ),
        encoding="utf-8",
    )
    config = ExperimentConfig.from_yaml(path)
    assert config.name == "demo"
    assert config.seed == 7
    assert config.runs[0].use_vitals is True


def test_the_shipped_phase2_config_is_valid() -> None:
    """The real config must parse, or the phase does not actually run."""
    root = Path(__file__).resolve().parents[1]
    config = ExperimentConfig.from_yaml(root / "configs/experiments/phase2_baselines.yaml")
    assert len(config.runs) == 4
    assert config.eval_split == "val", "the shipped config must not point at test"
    assert {r.use_vitals for r in config.runs} == {True, False}


# --- the test-split guard -------------------------------------------------


def test_test_split_is_refused_without_explicit_permission(processed: Path) -> None:
    """Hard Rule 8's practical defence: you cannot drift into tuning on test."""
    with pytest.raises(PermissionError, match="Hard Rule 8"):
        run_experiment(config_for(processed, split="test"), log_to_mlflow=False)


def test_test_split_works_when_explicitly_allowed(processed: Path) -> None:
    results = run_experiment(
        config_for(processed, split="test"), allow_test=True, log_to_mlflow=False
    )
    assert all(r.split == "test" for r in results)


# --- provenance -----------------------------------------------------------


def test_every_result_carries_its_provenance(processed: Path) -> None:
    """A metric whose code state is unknown cannot be reproduced."""
    results = run_experiment(config_for(processed), log_to_mlflow=False)
    for result in results:
        assert result.git_commit
        assert result.seed == 42
        assert result.timestamp
        assert result.n_train > 0


def test_git_commit_marks_an_uncommitted_tree_as_dirty() -> None:
    commit = git_commit()
    assert commit == "unknown" or len(commit.split("-")[0]) == 40


def test_demo_data_is_labelled_as_pipeline_check_only() -> None:
    """The honesty label must attach automatically, not by remembering to add it."""
    assert "PIPELINE CHECK ONLY" in data_note_for([rec(1, "x", R, source="mimic-iv-ed-demo")])
    assert data_note_for([rec(1, "x", R, source="ktas")]) == ""


# --- running --------------------------------------------------------------


def test_unlabelled_records_are_excluded_from_training(processed: Path) -> None:
    """The train fixture has 25 records, one without a label."""
    assert len(load_split(processed, "train")) == 25
    results = run_experiment(config_for(processed), log_to_mlflow=False)
    assert results[0].n_train == 24


def test_all_runs_produce_metrics(processed: Path) -> None:
    results = run_experiment(config_for(processed), log_to_mlflow=False)
    assert len(results) == 2
    for result in results:
        assert result.error is None
        assert result.metrics.n == 9
        assert result.metrics.support == {"GREEN": 3, "YELLOW": 3, "RED": 3}


def test_a_failing_run_is_recorded_not_silently_dropped(processed: Path) -> None:
    """A missing row in a results table reads as 'not tried', which is a lie."""
    config = ExperimentConfig(
        name="broken",
        runs=[RunSpec(name="nope", model="does_not_exist")],
        processed_dir=processed,
    )
    results = run_experiment(config, log_to_mlflow=False)
    assert len(results) == 1
    assert results[0].error is not None
    assert "does_not_exist" in results[0].error


def test_missing_processed_data_says_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_dataset.py"):
        load_split(tmp_path, "train")


def test_results_serialise_to_json(processed: Path, tmp_path: Path) -> None:
    results = run_experiment(config_for(processed), log_to_mlflow=False)
    path = results_to_json(results, tmp_path / "out.json")

    import json

    payload = json.loads(path.read_text())
    assert len(payload) == 2
    assert "metrics" in payload[0]
    assert "confusion" in payload[0]["metrics"]
    assert payload[0]["git_commit"]
