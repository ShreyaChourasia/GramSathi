"""Knowledge distillation: teach a small student to imitate the big teacher.

Quantisation alone will not get a 700 MB encoder onto a cheap phone — INT8 buys
roughly 4x, which is not enough. The bigger win is architectural: a student with
fewer layers and a narrower hidden size. Distillation is how it recovers accuracy
the size reduction would otherwise cost.

The student learns from two signals at once:

* the **soft targets** — the teacher's full probability distribution, which says
  not just "RED" but "RED, and YELLOW was a close second". That relative
  information is most of what distillation transfers, and it is exactly what a
  hard label throws away.
* the **true labels**, so the student is not merely copying the teacher's
  mistakes.

`temperature` softens both distributions before comparing them, which exposes
the small differences between the non-winning classes. The gradient of the soft
term scales as 1/T^2, so it is multiplied back up to keep the two terms balanced
as T changes — a detail that is easy to omit and that quietly makes the soft
term vanish when T is large.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DistillConfig:
    """How to compress, and how hard to push."""

    layers: int = 4
    hidden_size: int = 256
    intermediate_size: int = 1024
    attention_heads: int = 4
    temperature: float = 4.0
    # Weight on the teacher's soft targets vs the true labels. 0.7 leans toward
    # the teacher because that is the signal the small model cannot get
    # elsewhere, but keeps a real pull toward ground truth so the student does
    # not inherit the teacher's errors wholesale.
    alpha: float = 0.7
    epochs: int = 3
    learning_rate: float = 5e-5
    batch_size: int = 16


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    """Soft-target KL plus hard-label cross-entropy.

    The `temperature ** 2` factor is not cosmetic: softmax gradients shrink by
    1/T^2, so without it the soft term silently loses influence exactly when a
    high temperature was chosen to increase it.
    """
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature**2)
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1.0 - alpha) * hard


@dataclass
class DistillReport:
    """What happened during distillation."""

    teacher_parameters: int
    student_parameters: int
    compression_ratio: float
    epochs_run: int = 0
    losses: list[float] = field(default_factory=list)
    agreement_with_teacher: float = float("nan")
    notes: list[str] = field(default_factory=list)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_student_config(teacher_config: Any, config: DistillConfig) -> Any:
    """Shrink a teacher's architecture config into the student's.

    Copies the teacher's vocabulary and embedding conventions so the *same*
    tokenizer works for both — otherwise the student would need its own, and the
    tokenizer is a meaningful slice of the on-phone footprint.
    """
    student = type(teacher_config).from_dict(teacher_config.to_dict())
    student.num_hidden_layers = config.layers
    student.hidden_size = config.hidden_size
    student.intermediate_size = config.intermediate_size
    student.num_attention_heads = config.attention_heads
    if hasattr(student, "embedding_size"):
        # ALBERT-style models factorise the embedding; keep it consistent.
        student.embedding_size = config.hidden_size
    return student


def agreement_rate(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of inputs where two models predict the same class.

    The metric that matters for deployment: a student can match the teacher's
    *accuracy* while disagreeing on many individual cases, and for a triage aid
    the per-case behaviour is what a clinician signed off on.
    """
    if len(a) == 0:
        return float("nan")
    return float((a.argmax(dim=1) == b.argmax(dim=1)).float().mean())
