#!/usr/bin/env python3
"""Train the screening model on the processed splits.

SAFE FOR CREDENTIALED DATA: prints losses and counts, never record content.

    uv run python scripts/train_model.py --knowledge danger_signs
    uv run python scripts/train_model.py --knowledge none --epochs 1

The test split is never loaded (Hard Rule 8). Calibration happens on validation
at the end of training.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gramsaathi.core.assertion import AssertionEngine, PatientContext  # noqa: E402
from gramsaathi.core.knowledge import knowledge_sentences, match_rules  # noqa: E402
from gramsaathi.data.io import read_parquet  # noqa: E402
from gramsaathi.data.prompts import build_full_prompt  # noqa: E402
from gramsaathi.data.schema import PatientRecord  # noqa: E402
from gramsaathi.model.device import describe_device, select_device  # noqa: E402
from gramsaathi.model.encoder import ModelConfig, build_model  # noqa: E402
from gramsaathi.model.train import labels_for, train  # noqa: E402

RULE = "-" * 68


def build_prompts(
    records: list[PatientRecord], knowledge: str, engine: AssertionEngine
) -> list[str]:
    """Build the model input under one arm of the RQ1/RQ2 ablation.

    The three arms differ only in what is appended to the same patient prompt,
    so an accuracy difference between them is attributable to the knowledge
    source and nothing else.
    """
    prompts: list[str] = []
    for record in records:
        sentences: list[str] = []
        if knowledge == "danger_signs":
            patient = PatientContext(
                relation=record.narrator_relation,
                age_years=record.age_years,
                sex=record.sex.value if record.sex else None,
                pregnant=record.pregnant,
            )
            sentences = knowledge_sentences(
                match_rules(engine.analyse(record.free_text, patient), patient)
            )
        prompts.append(
            build_full_prompt(
                record,
                use_vitals=(knowledge == "vitals"),
                knowledge_sentences=sentences,
            )
        )
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--knowledge",
        choices=["none", "vitals", "danger_signs"],
        default="danger_signs",
        help="the RQ1/RQ2 ablation switch",
    )
    parser.add_argument("--processed-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="permit fetching the encoder (default: local cache only)",
    )
    args = parser.parse_args()

    config = ModelConfig.from_yaml()
    if args.epochs is not None:
        config = replace(config, epochs=args.epochs)
    if args.encoder is not None:
        config = replace(config, encoder=args.encoder)

    device = select_device(args.device)
    print(f"device: {describe_device(device)}")
    print(f"encoder: {config.encoder}  head: {config.head}  knowledge: {args.knowledge}")
    print(f"cost ratio under:over = {config.under_triage_cost}:{config.over_triage_cost}")

    train_records = [r for r in read_parquet(args.processed_dir / "train.parquet") if r.colour]
    val_records = [r for r in read_parquet(args.processed_dir / "val.parquet") if r.colour]
    print(f"\ntrain {len(train_records)} records | val {len(val_records)} records")

    if not train_records or not val_records:
        print("no labelled data — run scripts/build_dataset.py first")
        return 1

    engine = AssertionEngine()
    train_prompts = build_prompts(train_records, args.knowledge, engine)
    val_prompts = build_prompts(val_records, args.knowledge, engine)

    print("\nloading encoder")
    try:
        model, tokenizer = build_model(config, local_files_only=not args.allow_download)
    except OSError as exc:
        print(
            f"\ncould not load {config.encoder} from the local cache.\n"
            f"Run:  uv run python scripts/fetch_model.py --encoder {config.encoder}\n"
            f"(or pass --allow-download to fetch it now)\n\n{exc}"
        )
        return 1

    print(f"\nTRAINING ({config.epochs} epochs)")
    print(RULE)
    report = train(
        model,
        tokenizer,
        train_prompts,
        labels_for(train_records),
        val_prompts,
        labels_for(val_records),
        config,
        device=device,
        output_dir=args.out_dir / args.knowledge,
    )

    print("\nRESULT")
    print(RULE)
    print(f"  best epoch: {report.best_epoch + 1}")
    if report.calibration is not None:
        calibration = report.calibration
        print(
            f"  temperature:     {calibration.temperature:.3f}  (fitted on {calibration.fitted_on})"
        )
        print(f"  GREY threshold:  {calibration.grey_threshold:.3f}")
        print(
            f"  achieved RED sensitivity: {calibration.achieved_red_sensitivity:.3f} "
            f"(target {calibration.target_red_sensitivity})"
        )
        print(f"  coverage:        {calibration.achieved_coverage:.3f}")
        for note in calibration.notes:
            print(f"  ! {note}")
    for note in report.notes:
        print(f"  ! {note}")

    out = args.out_dir / args.knowledge
    out.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    payload["calibration"] = asdict(report.calibration) if report.calibration else None
    (out / "training_report.json").write_text(json.dumps(payload, indent=2, default=str))
    print(f"\n  wrote {out / 'training_report.json'}")

    if any("demo" in r.source_dataset for r in train_records):
        print(
            "\nNOTE: trained on the MIMIC demo (~64 patients, no GREEN in val/test).\n"
            "      PIPELINE CHECK ONLY. These weights support no conclusion."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
