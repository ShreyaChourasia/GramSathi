"""Export a trained model to ONNX, and quantise it to INT8.

ONNX rather than shipping PyTorch: `onnxruntime` is a fraction of the size of a
full torch install, runs on Android without a Python runtime, and is what the
Flutter app will actually load in Phase 8.

**Dynamic INT8 quantisation** is the default, as the build plan suggests. It
quantises weights ahead of time and activations on the fly, which means no
calibration dataset is needed — and we currently have no data worth calibrating
on (the MIMIC demo is 64 patients). Static quantisation would be a little faster
still but needs a representative sample, so it belongs after real data arrives.
The choice is a config value, not a constant, so it can be revisited without
touching this code. See decisions.md D-030.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

QuantisationScheme = Literal["dynamic_int8", "none"]

# The two tensors the model actually needs. Batch and sequence are both dynamic
# so one exported file serves every input length — a fixed shape would force
# padding every prompt to the maximum, which wastes phone CPU on short ones.
INPUT_NAMES = ["input_ids", "attention_mask"]
OUTPUT_NAMES = ["logits"]
DYNAMIC_AXES: dict[str, dict[int, str]] = {
    "input_ids": {0: "batch", 1: "sequence"},
    "attention_mask": {0: "batch", 1: "sequence"},
    "logits": {0: "batch"},
}


@dataclass(frozen=True)
class ExportResult:
    """Where the file went and how big it is."""

    path: Path
    size_mb: float
    scheme: str
    opset: int = 17
    notes: tuple[str, ...] = ()


def file_size_mb(path: Path) -> float:
    """Total size on disk in MB, INCLUDING external-data sidecars.

    ONNX stores tensors over 2 GB — and, with torch 2.14's exporter, tensors of
    any size — in a separate `.data` file next to the graph. Measuring only the
    `.onnx` file reported a 17 MB model as 0.0 MB, because the graph itself is
    26 KB of structure and every weight lives in the sidecar.

    In a phase whose whole purpose is measuring model size, that error would
    have produced a headline number wrong by a factor of 600. Anything sharing
    the model's stem is counted.
    """
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)

    total = path.stat().st_size
    for sibling in path.parent.glob(f"{path.name}*"):
        if sibling != path and sibling.is_file():
            total += sibling.stat().st_size
    return total / (1024 * 1024)


def export_onnx(
    model: torch.nn.Module,
    output_path: Path,
    max_length: int = 256,
    opset: int = 17,
    vocab_size: int = 30_000,
) -> ExportResult:
    """Trace the model to ONNX with dynamic batch and sequence axes.

    Exported in eval mode under `no_grad`: dropout must be off, or the traced
    graph would bake in training-time randomness and the on-phone model would
    give different answers from the one that was validated.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.eval().to("cpu")
    # A short dummy sequence is enough to trace the graph; the dynamic axes
    # handle every other length at run time.
    dummy_ids = torch.randint(0, min(vocab_size, 1000), (1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            str(output_path),
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes=DYNAMIC_AXES,
            opset_version=opset,
            do_constant_folding=True,
            # The TorchScript exporter, not torch 2.14's dynamo default. The
            # dynamo graph fails onnxruntime's shape inference during
            # quantisation ("Inferred shape and existing shape differ"), and a
            # model we cannot quantise is useless for this phase. Revisit when
            # the quantiser catches up.
            dynamo=False,
        )

    return ExportResult(
        path=output_path,
        size_mb=file_size_mb(output_path),
        scheme="fp32",
        opset=opset,
    )


def quantise_onnx(
    source: Path,
    output_path: Path,
    scheme: QuantisationScheme = "dynamic_int8",
) -> ExportResult:
    """Quantise an ONNX model to INT8.

    Dynamic quantisation converts the weights once, ahead of time, and computes
    activation scales per batch at run time. No calibration data is required,
    which matters because we have none worth using yet.
    """
    source, output_path = Path(source), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if scheme == "none":
        output_path.write_bytes(source.read_bytes())
        return ExportResult(output_path, file_size_mb(output_path), "fp32")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(source),
        model_output=str(output_path),
        # QInt8 rather than QUInt8: signed is the better-supported path on ARM
        # CPUs, which is what a cheap Android phone has.
        weight_type=QuantType.QInt8,
    )

    return ExportResult(
        path=output_path,
        size_mb=file_size_mb(output_path),
        scheme="dynamic_int8",
        notes=("activations are quantised per batch at run time",),
    )


class OnnxPredictor:
    """Runs an exported model. Satisfies the core's `Predictor` protocol.

    The same interface as `TransformerPredictor`, so `screen()` cannot tell the
    difference — which is what makes the parity test meaningful and what lets
    the app swap one for the other.
    """

    def __init__(
        self,
        model_path: Path,
        tokenizer: Any,
        max_length: int = 256,
        threads: int = 1,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        # One thread by default: a cheap phone has few cores and the app needs
        # them for the UI. Benchmarks report the thread count explicitly.
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_path = Path(model_path)

    def predict_logits(self, prompts: list[str]) -> Any:
        import numpy as np

        batch = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        outputs = self.session.run(
            None,
            {
                "input_ids": batch["input_ids"].astype(np.int64),
                "attention_mask": batch["attention_mask"].astype(np.int64),
            },
        )
        return outputs[0]
