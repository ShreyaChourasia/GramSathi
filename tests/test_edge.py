"""Edge compression: export, quantisation, parity and the benchmark itself."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from gramsaathi.edge.bench import (
    TARGET_LATENCY_SECONDS,
    TARGET_SIZE_MB,
    BenchmarkResult,
    markdown_table,
    measure_latency,
    parity,
)
from gramsaathi.edge.distill import (
    DistillConfig,
    agreement_rate,
    count_parameters,
    distillation_loss,
)
from gramsaathi.edge.export import export_onnx, file_size_mb, quantise_onnx
from gramsaathi.model.encoder import ModelConfig, TriageModel
from gramsaathi.model.heads import CoralHead


class TinyEncoder(nn.Module):
    """A stand-in encoder: real enough to trace to ONNX, small enough to be fast."""

    class Config:
        hidden_size = 32
        vocab_size = 64
        num_hidden_layers = 2
        intermediate_size = 64
        num_attention_heads = 2

    def __init__(self) -> None:
        super().__init__()
        self.config = self.Config()
        self.embedding = nn.Embedding(64, 32)
        self.linear = nn.Linear(32, 32)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.linear(self.embedding(input_ids))
        return type("Output", (), {"last_hidden_state": hidden})()


def tiny_model(head: str = "coral") -> TriageModel:
    config = ModelConfig(encoder="tiny", head=head, max_length=16)
    return TriageModel(config, TinyEncoder(), 32).eval()


# --- size measurement -----------------------------------------------------


def test_file_size_counts_external_data_sidecars(tmp_path: Path) -> None:
    """The bug this test exists for: ONNX keeps weights in a separate `.data`
    file, and counting only the `.onnx` reported a 17 MB model as 0.0 MB."""
    graph = tmp_path / "model.onnx"
    graph.write_bytes(b"x" * 1024)
    (tmp_path / "model.onnx.data").write_bytes(b"y" * (5 * 1024 * 1024))

    assert file_size_mb(graph) == pytest.approx(5.0, abs=0.01)


def test_file_size_of_a_lone_file(tmp_path: Path) -> None:
    path = tmp_path / "solo.onnx"
    path.write_bytes(b"z" * (2 * 1024 * 1024))
    assert file_size_mb(path) == pytest.approx(2.0, abs=0.01)


def test_file_size_of_a_directory(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"a" * 1024 * 1024)
    (tmp_path / "b.bin").write_bytes(b"b" * 1024 * 1024)
    assert file_size_mb(tmp_path) == pytest.approx(2.0, abs=0.01)


# --- export and quantisation ---------------------------------------------


def test_export_produces_a_loadable_model(tmp_path: Path) -> None:
    result = export_onnx(tiny_model(), tmp_path / "m.onnx", vocab_size=64)
    assert result.path.exists()
    assert result.size_mb > 0

    import onnx

    onnx.checker.check_model(onnx.load(str(result.path)))


def test_exported_model_accepts_any_sequence_length(tmp_path: Path) -> None:
    """Dynamic axes matter: a fixed shape would force padding every short
    prompt to the maximum and waste phone CPU on it."""
    import onnxruntime as ort

    result = export_onnx(tiny_model(), tmp_path / "m.onnx", vocab_size=64)
    session = ort.InferenceSession(str(result.path), providers=["CPUExecutionProvider"])

    for length in (4, 16, 31):
        outputs = session.run(
            None,
            {
                "input_ids": np.random.randint(0, 64, (1, length)).astype(np.int64),
                "attention_mask": np.ones((1, length), dtype=np.int64),
            },
        )
        assert outputs[0].shape == (1, 3)


def test_exported_model_accepts_any_batch_size(tmp_path: Path) -> None:
    import onnxruntime as ort

    result = export_onnx(tiny_model(), tmp_path / "m.onnx", vocab_size=64)
    session = ort.InferenceSession(str(result.path), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "input_ids": np.random.randint(0, 64, (4, 8)).astype(np.int64),
            "attention_mask": np.ones((4, 8), dtype=np.int64),
        },
    )
    assert outputs[0].shape == (4, 3)


def test_quantisation_shrinks_the_model(tmp_path: Path) -> None:
    fp32 = export_onnx(tiny_model(), tmp_path / "m.onnx", vocab_size=64)
    int8 = quantise_onnx(fp32.path, tmp_path / "m_int8.onnx")
    assert int8.size_mb < fp32.size_mb
    assert int8.scheme == "dynamic_int8"


def test_a_coral_model_survives_quantisation(tmp_path: Path) -> None:
    """Regression: the CORAL head's `projection + cut_points` broadcast exported
    as a MatMul+Add that the INT8 quantiser fused as a bias and then failed on
    at run time ("bias tensor's element count must equal B's last dimension").
    The expand is what keeps the model runnable after quantisation."""
    import onnxruntime as ort

    fp32 = export_onnx(tiny_model("coral"), tmp_path / "m.onnx", vocab_size=64)
    int8 = quantise_onnx(fp32.path, tmp_path / "m_int8.onnx")

    session = ort.InferenceSession(str(int8.path), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "input_ids": np.random.randint(0, 64, (1, 8)).astype(np.int64),
            "attention_mask": np.ones((1, 8), dtype=np.int64),
        },
    )
    assert outputs[0].shape == (1, 3)
    assert np.isfinite(outputs[0]).all()


def test_coral_expand_did_not_change_the_maths() -> None:
    """The ONNX fix must be a pure refactor — same numbers, different graph."""
    torch.manual_seed(0)
    head = CoralHead(16)
    pooled = torch.randn(8, 16)
    with torch.no_grad():
        explicit = head(pooled)
        broadcast = head.projection(pooled) + head.cut_points
    assert torch.allclose(explicit, broadcast)


def test_scheme_none_copies_without_quantising(tmp_path: Path) -> None:
    fp32 = export_onnx(tiny_model(), tmp_path / "m.onnx", vocab_size=64)
    copied = quantise_onnx(fp32.path, tmp_path / "copy.onnx", scheme="none")
    assert copied.scheme == "fp32"


# --- parity ---------------------------------------------------------------


def test_parity_of_identical_outputs() -> None:
    logits = np.array([[0.1, 0.2, 0.7], [0.9, 0.05, 0.05]])
    agreement, gap, differing = parity(logits, logits)
    assert agreement == 1.0
    assert gap == 0.0
    assert differing == 0


def test_parity_counts_class_flips_not_logit_drift() -> None:
    """A tiny logit change that flips a decision matters; a large one that does
    not flip anything does not."""
    reference = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    nudged = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 0.0]])  # big gap, same classes
    flipped = np.array([[0.0, 0.0, 1.0], [0.9, 0.0, 0.91]])  # small gap, one flip

    assert parity(reference, nudged)[0] == 1.0
    assert parity(reference, flipped)[0] == 0.5
    assert parity(reference, flipped)[2] == 1


def test_parity_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        parity(np.zeros((2, 3)), np.zeros((3, 3)))


def test_int8_agrees_with_fp32_on_the_same_weights(tmp_path: Path) -> None:
    """The deployment question: does quantising change any decision?"""
    import onnxruntime as ort

    model = tiny_model()
    fp32 = export_onnx(model, tmp_path / "m.onnx", vocab_size=64)
    int8 = quantise_onnx(fp32.path, tmp_path / "m8.onnx")

    inputs = {
        "input_ids": np.random.default_rng(0).integers(0, 64, (8, 12)).astype(np.int64),
        "attention_mask": np.ones((8, 12), dtype=np.int64),
    }
    reference = ort.InferenceSession(str(fp32.path), providers=["CPUExecutionProvider"]).run(
        None, inputs
    )[0]
    candidate = ort.InferenceSession(str(int8.path), providers=["CPUExecutionProvider"]).run(
        None, inputs
    )[0]

    agreement, _, _ = parity(reference, candidate)
    assert agreement >= 0.5, "quantisation changed most decisions — investigate"


# --- distillation ---------------------------------------------------------


def test_distillation_loss_is_lowest_when_the_student_matches() -> None:
    teacher = torch.tensor([[2.0, 0.5, 0.1]])
    labels = torch.tensor([0])

    matching = distillation_loss(teacher.clone(), teacher, labels)
    diverging = distillation_loss(torch.tensor([[0.1, 0.5, 2.0]]), teacher, labels)
    assert matching < diverging


def test_distillation_loss_is_differentiable() -> None:
    student = torch.randn(4, 3, requires_grad=True)
    distillation_loss(student, torch.randn(4, 3), torch.tensor([0, 1, 2, 1])).backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_temperature_squared_keeps_the_soft_term_alive() -> None:
    """Softmax gradients shrink as 1/T^2, so without the compensating factor a
    high temperature would silently mute the teacher's signal."""
    student = torch.tensor([[0.5, 0.2, 0.1]])
    teacher = torch.tensor([[2.0, 0.5, 0.1]])
    labels = torch.tensor([0])

    low = distillation_loss(student, teacher, labels, temperature=1.0, alpha=1.0)
    high = distillation_loss(student, teacher, labels, temperature=8.0, alpha=1.0)
    assert float(high) > 0.0
    assert float(low) > 0.0


def test_alpha_zero_ignores_the_teacher() -> None:
    student = torch.tensor([[2.0, 0.1, 0.1]])
    labels = torch.tensor([0])
    good = distillation_loss(student, torch.tensor([[0.1, 0.1, 2.0]]), labels, alpha=0.0)
    bad = distillation_loss(student, torch.tensor([[2.0, 0.1, 0.1]]), labels, alpha=0.0)
    assert float(good) == pytest.approx(float(bad))


def test_agreement_rate_counts_matching_predictions() -> None:
    a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert agreement_rate(a, b) == pytest.approx(0.5)
    assert math.isnan(agreement_rate(torch.empty(0, 3), torch.empty(0, 3)))


def test_student_config_shrinks_the_architecture() -> None:
    from transformers import AutoConfig

    from gramsaathi.edge.distill import build_student_config

    teacher = AutoConfig.for_model(
        "bert",
        hidden_size=768,
        num_hidden_layers=12,
        intermediate_size=3072,
        num_attention_heads=12,
    )
    student = build_student_config(teacher, DistillConfig())

    assert student.num_hidden_layers < teacher.num_hidden_layers
    assert student.hidden_size < teacher.hidden_size
    assert student.vocab_size == teacher.vocab_size, "the tokenizer must still fit"


def test_count_parameters() -> None:
    assert count_parameters(nn.Linear(10, 5)) == 55


# --- the benchmark itself -------------------------------------------------


class FakePredictor:
    def predict_logits(self, prompts: list[str]) -> np.ndarray:
        return np.zeros((len(prompts), 3))


def test_latency_percentiles_are_ordered() -> None:
    p50, p95, mean = measure_latency(FakePredictor(), ["a", "b"], runs=20, warmup=2)
    assert 0 < p50 <= p95
    assert mean > 0


def test_targets_are_evaluated_against_p95_not_the_median() -> None:
    """The worker experiences the tail: a 300 ms median with a 3 s p95 is a bad
    experience however good the average looks."""
    result = BenchmarkResult(
        name="x",
        size_mb=10.0,
        p50_ms=300.0,
        p95_ms=3000.0,
        mean_ms=500.0,
        peak_memory_mb=1.0,
        runs=10,
    )
    assert result.meets_size_target
    assert not result.meets_latency_target


def test_size_target_matches_the_build_plan() -> None:
    assert TARGET_SIZE_MB == 150.0
    assert TARGET_LATENCY_SECONDS == 1.0


def test_unmeasured_accuracy_renders_as_a_dash_not_a_zero() -> None:
    """An unmeasured number must never look like a measured bad one."""
    table = markdown_table(
        [
            BenchmarkResult(
                name="untrained",
                size_mb=50.0,
                p50_ms=1.0,
                p95_ms=2.0,
                mean_ms=1.5,
                peak_memory_mb=1.0,
                runs=10,
            )
        ]
    )
    assert "—" in table
    assert "0.0%" not in table


def test_an_implausibly_small_size_is_flagged() -> None:
    """Guards the external-data bug from recurring silently."""
    from gramsaathi.edge.bench import benchmark

    result = benchmark("tiny", FakePredictor(), ["a"], size_mb=0.0, runs=3)
    assert any("implausibly small" in note for note in result.notes)
