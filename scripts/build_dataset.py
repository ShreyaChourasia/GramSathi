#!/usr/bin/env python3
"""Load every available dataset, split it by patient, write parquet, print aggregates.

SAFE FOR CREDENTIALED DATA. This script prints counts, medians and percentages
only — never a row, a chief complaint or an identifier. That is deliberate:
under the PhysioNet data use agreement Priyam runs it locally on full MIMIC and
can paste the output back without disclosing patient-level data.

Usage:
    uv run python scripts/build_dataset.py                    # everything found
    uv run python scripts/build_dataset.py --source mimic-demo
    uv run python scripts/build_dataset.py --mimic-root data/raw/mimic-iv-ed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from gramsaathi.core.labels import SEVERITY_ORDER  # noqa: E402
from gramsaathi.data.io import write_parquet  # noqa: E402
from gramsaathi.data.loaders import load_ktas, load_mimic_ed, summarise  # noqa: E402
from gramsaathi.data.schema import PatientRecord  # noqa: E402
from gramsaathi.data.splits import assert_no_patient_leak, split_by_patient  # noqa: E402

SEVERITY_COLOURS = [c.value for c in SEVERITY_ORDER]

DEFAULT_MIMIC_DEMO = REPO_ROOT / "data" / "raw" / "mimic-iv-ed-demo-2.2"
DEFAULT_KTAS = REPO_ROOT / "data" / "raw" / "ktas" / "data.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "processed"

RULE = "-" * 68


def _display(path: Path) -> str:
    """Show a repo-relative path when possible; --out-dir may point anywhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _print_vitals_coverage(records: list[PatientRecord]) -> None:
    """Percentage of records with each vital, plus its median.

    The median temperature is the quick check that the Fahrenheit-to-Celsius
    conversion in the MIMIC loader is right: it should sit near 37 C. If it
    reads ~98, the conversion did not happen.
    """
    frame = pd.DataFrame([r.vitals.model_dump() for r in records])
    if frame.empty:
        print("  (no records)")
        return

    print(f"  {'vital':<18}{'present':>10}{'median':>10}")
    for column in frame.columns:
        present = int(frame[column].notna().sum())
        pct = 100.0 * present / len(frame)
        median = frame[column].median()
        shown = "-" if pd.isna(median) else f"{median:.1f}"
        print(f"  {column:<18}{present:>6} ({pct:>3.0f}%){shown:>10}")


def _print_summary(title: str, records: list[PatientRecord]) -> None:
    print(f"\n{title}")
    print(RULE)
    report = summarise(records)
    print(f"  records: {report['n_records']}   patients: {report['n_patients']}")
    print(f"  by source: {report['by_source']}")
    print(f"  by colour: {report['by_colour']}")
    n = report["n_records"] or 1
    with_vitals = report["with_any_vitals"]
    print(f"  with >=1 vital recorded: {with_vitals} ({100 * with_vitals / n:.0f}%)")
    print()
    _print_vitals_coverage(records)


def _print_warnings(records: list[PatientRecord], summary: dict[str, dict[str, int]]) -> None:
    """Flag conditions that would silently corrupt downstream metrics.

    These are printed loudly rather than raised, because on a tiny demo they are
    expected and on full data they may be real. Either way the person running
    this must see them before trusting any number computed afterwards.
    """
    problems: list[str] = []

    unlabelled = sum(1 for r in records if r.colour is None)
    if unlabelled:
        problems.append(
            f"{unlabelled} record(s) have no usable label and are written to parquet "
            f"with colour=None. Training and metrics MUST filter these out."
        )

    for colour in SEVERITY_COLOURS:
        empty = [name for name, stats in summary.items() if stats.get(colour, 0) == 0]
        if empty:
            total = sum(stats.get(colour, 0) for stats in summary.values())
            problems.append(
                f"{colour} is absent from: {', '.join(empty)} (only {total} in the whole "
                f"dataset). Per-class recall/precision for {colour} is undefined there."
            )

    if not problems:
        return

    print("\nWARNINGS")
    print(RULE)
    for problem in problems:
        print(f"  ! {problem}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_DEMO)
    parser.add_argument("--ktas-path", type=Path, default=DEFAULT_KTAS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source",
        choices=["all", "mimic-demo", "mimic-full", "ktas"],
        default="all",
        help="which sources to load; 'mimic-full' just labels the output differently",
    )
    args = parser.parse_args()

    records: list[PatientRecord] = []

    want_mimic = args.source in ("all", "mimic-demo", "mimic-full")
    if want_mimic and args.mimic_root.exists():
        name = "mimic-iv-ed" if args.source == "mimic-full" else "mimic-iv-ed-demo"
        loaded = load_mimic_ed(args.mimic_root, source_name=name)
        print(f"loaded {len(loaded)} records from {args.mimic_root}")
        records += loaded
    elif want_mimic:
        print(f"skipping MIMIC: {args.mimic_root} not found")

    if args.source in ("all", "ktas") and args.ktas_path.exists():
        loaded = load_ktas(args.ktas_path)
        print(f"loaded {len(loaded)} records from {args.ktas_path}")
        records += loaded
    elif args.source in ("all", "ktas"):
        print(f"skipping KTAS: {args.ktas_path} not found")

    if not records:
        print(
            "\nNo data found. Download the open-access MIMIC-IV-ED demo from\n"
            "  https://physionet.org/content/mimic-iv-ed-demo/2.2/\n"
            "put the ZIP in the project root and run:  make data-demo"
        )
        return 1

    _print_summary("ALL RECORDS", records)

    result = split_by_patient(records, seed=args.seed)
    assert_no_patient_leak(result)  # enforced on every run, not only in tests

    print(f"\nSPLITS (patient-grouped, seed={args.seed})")
    print(RULE)
    summary = result.summary()
    for name, stats in summary.items():
        print(f"  {name:<6} {json.dumps(stats)}")

    _print_warnings(records, summary)

    print(f"\nWRITING to {args.out_dir}")
    print(RULE)
    for name, split_records in result.as_dict().items():
        path = write_parquet(split_records, args.out_dir / f"{name}.parquet")
        print(f"  {_display(path)}  ({len(split_records)} records)")

    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))

    is_demo = any(r.source_dataset.endswith("demo") for r in records)
    if is_demo:
        print(
            "\nNOTE: the MIMIC demo has ~100 patients. Anything computed from it is a\n"
            "      PIPELINE CHECK ONLY and supports no conclusion."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
