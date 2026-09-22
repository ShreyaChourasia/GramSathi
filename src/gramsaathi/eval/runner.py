"""Config-driven experiment runner.

Every experiment is a YAML file, so a result can always be traced back to the
exact settings that produced it. Each run logs its config, seed, git commit and
metrics to a local MLflow store (`mlruns/`, gitignored).

TEST SPLIT PROTECTION. Evaluation defaults to the **validation** split. Touching
the test split requires passing `allow_test=True` explicitly, and the runner
prints a warning when you do. This is not bureaucracy: Hard Rule 8 requires the
abstention threshold to be calibrated on validation and never on test, and the
easiest way to break that rule is to look at test repeatedly while tuning until
something "works".
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from gramsaathi.core.labels import Colour
from gramsaathi.data.io import read_parquet
from gramsaathi.data.schema import PatientRecord
from gramsaathi.eval.baselines import build_baseline, colours_of, labelled_only
from gramsaathi.eval.metrics import TriageMetrics, evaluate

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED = REPO_ROOT / "data" / "processed"
DEFAULT_MLRUNS = REPO_ROOT / "mlruns"
# MLflow 3 deprecated the plain-directory store, so tracking goes to a local
# SQLite file inside the same gitignored folder. Still entirely local — nothing
# is sent anywhere, which matters because runs on credentialed data log here.
DEFAULT_TRACKING_URI = f"sqlite:///{DEFAULT_MLRUNS / 'mlflow.db'}"


def git_commit() -> str:
    """Current commit hash, with a `-dirty` suffix if the tree has changes.

    Recorded with every result. A metric whose code state is unknown is a metric
    that cannot be reproduced, and `-dirty` is the honest label for "this was run
    on uncommitted code".
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@dataclass(frozen=True)
class RunSpec:
    """One row of an experiment: which model, which ablation arm."""

    name: str
    model: str
    use_vitals: bool = False
    knowledge: str = "none"  # none | vitals | danger_signs (Phase 3+)


@dataclass(frozen=True)
class ExperimentConfig:
    """A whole experiment file."""

    name: str
    runs: list[RunSpec]
    seed: int = 42
    processed_dir: Path = DEFAULT_PROCESSED
    eval_split: str = "val"
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        processed = raw.get("processed_dir")
        return cls(
            name=raw["name"],
            runs=[RunSpec(**run) for run in raw["runs"]],
            seed=int(raw.get("seed", 42)),
            processed_dir=Path(processed) if processed else DEFAULT_PROCESSED,
            eval_split=raw.get("eval_split", "val"),
            notes=raw.get("notes", ""),
        )


@dataclass(frozen=True)
class RunResult:
    """Everything needed to reproduce and report one run."""

    spec: RunSpec
    experiment: str
    split: str
    seed: int
    git_commit: str
    timestamp: str
    metrics: TriageMetrics
    n_train: int
    data_note: str = ""
    error: str | None = None

    def row(self) -> dict[str, Any]:
        """Flat dict for a results table."""
        return {
            "run": self.spec.name,
            "model": self.spec.model,
            "vitals": self.spec.use_vitals,
            "knowledge": self.spec.knowledge,
            "split": self.split,
            **self.metrics.scalar_metrics(),
        }


def load_split(processed_dir: Path, split: str) -> list[PatientRecord]:
    path = Path(processed_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `uv run python scripts/build_dataset.py` first"
        )
    return read_parquet(path)


def data_note_for(records: list[PatientRecord]) -> str:
    """The honesty label that must travel with every number from this data."""
    if any("demo" in r.source_dataset for r in records):
        return "PIPELINE CHECK ONLY — MIMIC demo (~64 patients, no GREEN in val/test)"
    return ""


def run_experiment(
    config: ExperimentConfig,
    *,
    allow_test: bool = False,
    log_to_mlflow: bool = True,
) -> list[RunResult]:
    """Fit each run on train, evaluate on the configured split, return results."""
    split = config.eval_split
    if split == "test" and not allow_test:
        raise PermissionError(
            "evaluating on the test split requires allow_test=True. Hard Rule 8: the "
            "abstention threshold is calibrated on validation, never on test. Use "
            "eval_split: val while developing."
        )
    if split == "test":
        print("!! Evaluating on TEST. This should happen once, at the end, not while tuning.")

    train = labelled_only(load_split(config.processed_dir, "train"))
    held_out = labelled_only(load_split(config.processed_dir, split))
    note = data_note_for(train + held_out)

    y_true: list[Colour] = colours_of(held_out)
    commit = git_commit()
    results: list[RunResult] = []

    for spec in config.runs:
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            model = build_baseline(spec.model, seed=config.seed)
            model.fit(train, use_vitals=spec.use_vitals)
            predictions = model.predict(held_out, use_vitals=spec.use_vitals)
            metrics = evaluate(
                y_true,
                [p.colour for p in predictions],
                confidence=[p.confidence for p in predictions],
            )
            error = None
        except (ValueError, KeyError, RuntimeError) as exc:
            # A run that cannot be fitted is recorded as a failure, not skipped —
            # a missing row in a results table is easy to misread as "not tried".
            metrics = evaluate([Colour.GREEN], [Colour.GREY])
            error = f"{type(exc).__name__}: {exc}"
            print(f"  !! {spec.name} failed: {error}")

        results.append(
            RunResult(
                spec=spec,
                experiment=config.name,
                split=split,
                seed=config.seed,
                git_commit=commit,
                timestamp=timestamp,
                metrics=metrics,
                n_train=len(train),
                data_note=note,
                error=error,
            )
        )

    if log_to_mlflow:
        _log_to_mlflow(config, results)
    return results


def _log_to_mlflow(config: ExperimentConfig, results: list[RunResult]) -> None:
    """Log params and metrics locally. Never fails the experiment."""
    try:
        import mlflow
    except ImportError:
        print("  (mlflow not installed; skipping tracking)")
        return

    try:
        DEFAULT_MLRUNS.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(DEFAULT_TRACKING_URI)
        mlflow.set_experiment(config.name)

        for result in results:
            with mlflow.start_run(run_name=result.spec.name):
                mlflow.log_params(
                    {
                        "model": result.spec.model,
                        "use_vitals": result.spec.use_vitals,
                        "knowledge": result.spec.knowledge,
                        "seed": result.seed,
                        "split": result.split,
                        "git_commit": result.git_commit,
                        "n_train": result.n_train,
                    }
                )
                mlflow.set_tag("data_note", result.data_note)
                if result.error:
                    mlflow.set_tag("error", result.error)
                clean = {
                    k: v
                    for k, v in result.metrics.scalar_metrics().items()
                    if v == v  # drop NaN; mlflow stores it unhelpfully
                }
                mlflow.log_metrics(clean)
                mlflow.log_dict(result.metrics.confusion, "confusion_matrix.json")
    except Exception as exc:  # noqa: BLE001 - tracking must never break an experiment
        print(f"  (mlflow logging failed, results still returned: {exc})")


def results_to_json(results: list[RunResult], path: Path) -> Path:
    """Write the full results, including confusion matrices, for the report step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "run": r.spec.name,
            "model": r.spec.model,
            "use_vitals": r.spec.use_vitals,
            "knowledge": r.spec.knowledge,
            "experiment": r.experiment,
            "split": r.split,
            "seed": r.seed,
            "git_commit": r.git_commit,
            "timestamp": r.timestamp,
            "n_train": r.n_train,
            "data_note": r.data_note,
            "error": r.error,
            "metrics": r.metrics.as_dict(),
        }
        for r in results
    ]
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
