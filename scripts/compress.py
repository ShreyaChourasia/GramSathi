#!/usr/bin/env python3
"""Compress the screening model for a phone, and benchmark what it cost.

    uv run python scripts/compress.py                      # the configured encoder
    uv run python scripts/compress.py --encoder google/bert_uncased_L-2_H-128_A-2
    uv run python scripts/compress.py --architecture-only  # no pretrained weights

`--architecture-only` builds the model from its config with random weights.
Size and latency depend only on the architecture, so those numbers are real and
comparable; accuracy is not measurable that way and is reported as unmeasured
rather than left blank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


from gramsaathi.edge.bench import (  # noqa: E402
    TARGET_LATENCY_SECONDS,
    TARGET_SIZE_MB,
    benchmark,
    markdown_table,
    parity,
)
from gramsaathi.edge.distill import (  # noqa: E402
    DistillConfig,
    build_student_config,
    count_parameters,
)
from gramsaathi.edge.export import (  # noqa: E402
    OnnxPredictor,
    export_onnx,
    quantise_onnx,
)
from gramsaathi.model.encoder import ModelConfig, TriageModel  # noqa: E402

RULE = "-" * 74

# Representative prompts. Short: real chief complaints are terse, and padding
# every benchmark input to 256 tokens would measure the padding, not the model.
PROMPTS = [
    "Patient: 58 year old male.\nReported problem: seene mein dard aur saans phool rahi hai",
    "Patient: 2 year old.\nReported problem: bacha doodh nahi pi raha, bukhar hai",
    "Reported problem: saanp ne kaata hai",
    "Patient: 30 year old female.\nReported problem: bukhar aur ulti",
    "Reported problem: chest pain and shortness of breath",
]


def build_from_config(name: str, local_only: bool = True) -> tuple[TriageModel, object, int]:
    """Build the model, loading pretrained weights if they are cached."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_only)
    encoder = AutoModel.from_pretrained(name, local_files_only=local_only)
    config = ModelConfig.from_yaml()
    return (
        TriageModel(config, encoder, encoder.config.hidden_size),
        tokenizer,
        encoder.config.vocab_size,
    )


def build_architecture_only(name: str) -> tuple[TriageModel, object, int]:
    """Build the same architecture with random weights, from the config alone.

    Valid for size and latency: an INT8 model occupies the same bytes and runs
    the same kernels whether its weights were trained or randomised. NOT valid
    for accuracy, which is why the caller labels those results unmeasured.
    """
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    architecture = AutoConfig.from_pretrained(name, local_files_only=True)
    encoder = AutoModel.from_config(architecture)
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    config = ModelConfig.from_yaml()
    return (
        TriageModel(config, encoder, architecture.hidden_size),
        tokenizer,
        architecture.vocab_size,
    )


def report_parameter_budget(vocab_size: int, hidden: int, layers: int, intermediate: int) -> None:
    """Show where the parameters actually are.

    Worth printing because the answer is often surprising: for a multilingual
    encoder the embedding table can outweigh every transformer layer combined,
    and in that case shrinking layers is the wrong lever.
    """
    embedding = vocab_size * hidden
    per_layer = 4 * hidden * hidden + 2 * hidden * intermediate
    layer_total = per_layer * layers
    total = embedding + layer_total

    print(f"\n  WHERE THE PARAMETERS ARE (vocab {vocab_size:,})")
    print(f"  {RULE}")
    print(f"    embedding table   {embedding / 1e6:>8.1f}M  ({100 * embedding / total:>4.1f}%)")
    print(
        f"    {layers} transformer layers {layer_total / 1e6:>6.1f}M  "
        f"({100 * layer_total / total:>4.1f}%)"
    )
    print(f"    total             {total / 1e6:>8.1f}M   ~{total * 4 / 1e6:.0f} MB in fp32")
    if embedding > layer_total:
        print(
            "\n    ! The embedding table is larger than all the layers combined.\n"
            "      Distilling layers cannot fix that — the vocabulary has to shrink."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "models" / "edge")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--architecture-only",
        action="store_true",
        help="build from config with random weights (size/latency only)",
    )
    parser.add_argument("--skip-student", action="store_true")
    args = parser.parse_args()

    config = ModelConfig.from_yaml()
    encoder_name = args.encoder or config.encoder
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"encoder: {encoder_name}")
    print(f"targets: under {TARGET_SIZE_MB:.0f} MB, under {TARGET_LATENCY_SECONDS:.0f}s per screen")

    try:
        if args.architecture_only:
            teacher, tokenizer, vocab_size = build_architecture_only(encoder_name)
            weights_note = "RANDOM WEIGHTS — size and latency only"
        else:
            teacher, tokenizer, vocab_size = build_from_config(encoder_name)
            weights_note = "pretrained weights"
    except OSError as exc:
        print(
            f"\ncould not load {encoder_name} from the local cache.\n"
            f"Run:  uv run python scripts/fetch_model.py --encoder {encoder_name}\n"
            f"or pass --architecture-only to measure size and latency without weights.\n\n{exc}"
        )
        return 1

    print(f"weights: {weights_note}")
    teacher_parameters = count_parameters(teacher)
    print(f"teacher parameters: {teacher_parameters / 1e6:.1f}M")

    architecture = teacher.encoder.config
    report_parameter_budget(
        vocab_size,
        architecture.hidden_size,
        architecture.num_hidden_layers,
        architecture.intermediate_size,
    )

    results = []
    reference_logits = None

    # --- teacher: fp32 ONNX -------------------------------------------
    print("\n  EXPORTING")
    print(f"  {RULE}")
    fp32 = export_onnx(teacher, args.out_dir / "teacher_fp32.onnx", vocab_size=vocab_size)
    print(f"    teacher fp32   {fp32.size_mb:>8.1f} MB")

    teacher_predictor = OnnxPredictor(fp32.path, tokenizer, threads=args.threads)
    reference_logits = teacher_predictor.predict_logits(PROMPTS)
    results.append(
        benchmark(
            "teacher fp32",
            teacher_predictor,
            PROMPTS,
            fp32.size_mb,
            runs=args.runs,
            threads=args.threads,
        )
    )

    # --- teacher: INT8 -------------------------------------------------
    int8 = quantise_onnx(fp32.path, args.out_dir / "teacher_int8.onnx")
    print(
        f"    teacher int8   {int8.size_mb:>8.1f} MB  ({fp32.size_mb / int8.size_mb:.1f}x smaller)"
    )

    int8_predictor = OnnxPredictor(int8.path, tokenizer, threads=args.threads)
    results.append(
        benchmark(
            "teacher int8",
            int8_predictor,
            PROMPTS,
            int8.size_mb,
            runs=args.runs,
            threads=args.threads,
            reference_logits=reference_logits,
        )
    )

    # --- student: distilled architecture, then INT8 ---------------------
    if not args.skip_student:
        from transformers import AutoModel

        distill = DistillConfig()
        student_architecture = build_student_config(architecture, distill)
        student_encoder = AutoModel.from_config(student_architecture)
        student = TriageModel(config, student_encoder, distill.hidden_size)
        student_parameters = count_parameters(student)
        ratio = teacher_parameters / student_parameters
        print(f"\n    student parameters: {student_parameters / 1e6:.1f}M ({ratio:.1f}x)")
        if ratio < 1.0:
            # Easy to miss in a table: the distil config targets MuRIL's 768
            # hidden size, so against a smaller teacher it UPSIZES. Reporting
            # that as compression would be plainly false.
            print(
                f"    ! The student is LARGER than the teacher. DistillConfig "
                f"(hidden={distill.hidden_size}, layers={distill.layers}) is sized for a "
                f"base-size encoder;\n      this teacher has hidden="
                f"{architecture.hidden_size}, layers={architecture.num_hidden_layers}. "
                f"Not a compression result."
            )

        student_fp32 = export_onnx(
            student, args.out_dir / "student_fp32.onnx", vocab_size=vocab_size
        )
        student_int8 = quantise_onnx(student_fp32.path, args.out_dir / "student_int8.onnx")
        print(f"    student fp32   {student_fp32.size_mb:>8.1f} MB")
        print(f"    student int8   {student_int8.size_mb:>8.1f} MB")

        for label, exported in (("student fp32", student_fp32), ("student int8", student_int8)):
            predictor = OnnxPredictor(exported.path, tokenizer, threads=args.threads)
            result = benchmark(
                label, predictor, PROMPTS, exported.size_mb, runs=args.runs, threads=args.threads
            )
            result.notes.append("student is UNTRAINED — distillation needs a trained teacher")
            results.append(result)

    # --- parity ---------------------------------------------------------
    print("\n  PARITY (int8 vs fp32, same weights)")
    print(f"  {RULE}")
    agreement, max_gap, disagreeing = parity(
        reference_logits, int8_predictor.predict_logits(PROMPTS)
    )
    print(f"    class agreement: {agreement:.1%}  ({disagreeing}/{len(PROMPTS)} differ)")
    print(f"    max logit gap:   {max_gap:.4f}")

    # --- table ----------------------------------------------------------
    print(f"\n  BENCHMARK  (CPU, {args.threads} thread(s), {args.runs} runs, batch 1)")
    print(f"  {RULE}")
    table = markdown_table(results)
    print(table)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = args.results_dir / "phase6_edge.md"
    caveat = (
        "**RANDOM WEIGHTS.** Size and latency are real — they depend only on the\n"
        "architecture. Accuracy and RED sensitivity are NOT measured and are shown\n"
        "as em dashes, not as blanks or zeros.\n"
        if args.architecture_only
        else "Accuracy is not measured: Phase 4 trained no real model.\n"
    )
    report.write_text(
        f"# Phase 6 — edge compression\n\n"
        f"- Encoder: `{encoder_name}`\n"
        f"- Weights: {weights_note}\n"
        f"- Hardware: CPU, {args.threads} thread(s), batch 1, {args.runs} runs\n"
        f"- Targets: under {TARGET_SIZE_MB:.0f} MB, "
        f"under {TARGET_LATENCY_SECONDS:.0f}s per screen\n\n"
        f"> {caveat}\n"
        f"## Results\n\n{table}\n\n"
        f"## Parity (int8 vs fp32)\n\n"
        f"- Class agreement: {agreement:.1%}\n"
        f"- Max absolute logit difference: {max_gap:.4f}\n",
        encoding="utf-8",
    )
    (args.results_dir / "phase6_edge.json").write_text(
        json.dumps([r.as_dict() for r in results], indent=2), encoding="utf-8"
    )
    print(f"\n  wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
