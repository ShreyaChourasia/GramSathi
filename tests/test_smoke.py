"""Basic checks that the package imports and the demo data loads if present."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = REPO_ROOT / "data" / "raw" / "mimic-iv-ed-demo-2.2"


def test_package_imports() -> None:
    import gramsaathi

    assert gramsaathi.__version__


@pytest.mark.parametrize(
    "module",
    [
        "gramsaathi.data",
        "gramsaathi.core",
        "gramsaathi.agents",
        "gramsaathi.eval",
        "gramsaathi.edge",
        "gramsaathi.api",
    ],
)
def test_subpackages_import(module: str) -> None:
    __import__(module)


def _find_triage_table() -> Path | None:
    """Locate the demo's triage table, which may be .csv or .csv.gz at any depth."""
    if not DEMO_ROOT.is_dir():
        return None
    for pattern in ("**/triage.csv.gz", "**/triage.csv"):
        match = next(iter(sorted(DEMO_ROOT.glob(pattern))), None)
        if match is not None:
            return match
    return None


@pytest.mark.needs_demo_data
def test_demo_triage_table_loads() -> None:
    """Load the demo triage table if it is present; skip cleanly if it is not.

    The demo is open access, so reading it is allowed. It has ~100 patients —
    it proves the pipeline runs and nothing more.
    """
    triage_path = _find_triage_table()
    if triage_path is None:
        pytest.skip(f"MIMIC-IV-ED demo not found under {DEMO_ROOT} — run `make data-demo`")

    import pandas as pd

    df = pd.read_csv(triage_path, nrows=50)

    assert len(df) > 0
    assert "stay_id" in df.columns
    assert "acuity" in df.columns
