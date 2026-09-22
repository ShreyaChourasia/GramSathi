#!/usr/bin/env python3
"""Run an experiment and write a markdown results table to results/.

SAFE FOR CREDENTIALED DATA: prints metrics and counts, never record content.

Usage:
    uv run python scripts/report.py configs/experiments/phase2_baselines.yaml
    uv run python scripts/report.py <config> --allow-test     # final eval only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gramsaathi.eval.runner import (  # noqa: E402
    ExperimentConfig,
    RunResult,
    results_to_json,
    run_experiment,
)

# Safety numbers first; accuracy-style numbers after. Lower is better for the
# first three, which is why the arrow is in the header rather than implied.
COLUMNS: list[tuple[str, str]] = [
    ("run", "Run"),
    ("vitals", "Vitals"),
    ("missed_red_rate", "Missed RED ↓"),
    ("red_sent_home_rate", "RED→GREEN ↓"),
    ("under_triage_rate", "Under-triage ↓"),
    ("over_referral_rate", "Over-referral ↓"),
    ("red_sensitivity", "RED sens ↑"),
    ("macro_f1", "Macro F1 ↑"),
    ("quadratic_weighted_kappa", "QWK ↑"),
    ("accuracy", "Acc ↑"),
    ("coverage", "Coverage"),
]


def _format(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "—" if value != value else f"{value:.3f}"  # NaN -> em dash
    return str(value)


def markdown_table(results: list[RunResult]) -> str:
    rows = [r.row() for r in results]
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    divider = "|" + "|".join("---" for _ in COLUMNS) + "|"
    body = [
        "| " + " | ".join(_format(row.get(key, "")) for key, _ in COLUMNS) + " |" for row in rows
    ]
    return "\n".join([header, divider, *body])


def confusion_block(result: RunResult) -> str:
    matrix = result.metrics.confusion
    if not matrix:
        return ""
    columns = list(next(iter(matrix.values())))
    lines = [
        f"**{result.spec.name}** (rows = truth, columns = prediction)",
        "",
        "| truth \\ pred | " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in range(len(columns) + 1)) + "|",
    ]
    lines += [
        f"| **{truth}** | " + " | ".join(str(counts[c]) for c in columns) + " |"
        for truth, counts in matrix.items()
    ]
    return "\n".join(lines)


def build_report(config: ExperimentConfig, results: list[RunResult]) -> str:
    first = results[0]
    note = first.data_note
    errors = [r for r in results if r.error]

    parts = [
        f"# Results — {config.name}",
        "",
        f"- **Split evaluated:** `{first.split}`",
        f"- **Seed:** {config.seed}",
        f"- **Git commit:** `{first.git_commit}`",
        f"- **Generated:** {first.timestamp}",
        f"- **Training records:** {first.n_train}",
        "",
    ]

    if note:
        parts += [f"> ⚠️ **{note}**", ">", "> These numbers check that the pipeline runs.", ""]

    if config.notes:
        parts += [config.notes.strip(), ""]

    parts += ["## Metrics", "", markdown_table(results), ""]

    parts += [
        "Arrows show the good direction. `missed_red_rate` is the headline safety number;",
        "read it together with `over_referral_rate`, since a model that predicts RED for",
        "everyone scores a perfect 0.000 on the first and a terrible score on the second.",
        "",
    ]

    if errors:
        parts += ["## Failed runs", ""]
        parts += [f"- **{r.spec.name}**: `{r.error}`" for r in errors]
        parts += [""]

    parts += ["## Confusion matrices", ""]
    for result in results:
        if not result.error:
            parts += [confusion_block(result), ""]

    support = first.metrics.support
    parts += [
        "## Support",
        "",
        f"Class counts in the `{first.split}` split: "
        + ", ".join(f"{k} {v}" for k, v in support.items()),
        "",
    ]
    if any(v == 0 for v in support.values()):
        absent = [k for k, v in support.items() if v == 0]
        parts += [
            f"> ⚠️ **{', '.join(absent)} has no examples in this split.** Per-class and",
            "> macro-averaged metrics are undefined or misleading for it.",
            "",
        ]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="permit evaluation on the test split (final evaluation only)",
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    print(
        f"running experiment '{config.name}' ({len(config.runs)} runs) on split "
        f"'{config.eval_split}'"
    )

    results = run_experiment(config, allow_test=args.allow_test, log_to_mlflow=not args.no_mlflow)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / f"{config.name}.md"
    report_path.write_text(build_report(config, results), encoding="utf-8")
    json_path = results_to_json(results, args.out_dir / f"{config.name}.json")

    print(f"\nwrote {report_path}")
    print(f"wrote {json_path}")
    print()
    print(markdown_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
