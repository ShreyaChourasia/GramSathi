"""Classification heads and losses for an ordered, safety-critical label.

GREEN < YELLOW < RED is an *ordinal* scale, and the two mistakes are not equally
bad. Both facts are built into the heads and losses here rather than left to a
plain cross-entropy that treats every confusion as identical.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

N_CLASSES = 3  # GREEN, YELLOW, RED


class CoralHead(nn.Module):
    """CORAL-style ordinal head.

    Instead of three independent class scores, it learns *two* cumulative
    questions — "is this at least YELLOW?" and "is this at least RED?" — sharing
    one weight vector with separate biases. The shared weights are what
    guarantee the two answers stay consistent: the model cannot say "at least
    RED" is more likely than "at least YELLOW", which an unconstrained
    three-way classifier can and does.

    That consistency matters for us because the abstention threshold and the
    override both assume the ordering is real.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, 1, bias=False)
        # One bias per cut point: >= YELLOW, >= RED.
        self.cut_points = nn.Parameter(torch.zeros(N_CLASSES - 1))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """Return the two cumulative logits, shape (batch, 2).

        The projection is expanded to (batch, 2) EXPLICITLY before adding the
        cut points, rather than relying on broadcasting. Both compute the same
        thing in PyTorch, but broadcasting exports to ONNX as a MatMul followed
        by an Add that onnxruntime's INT8 quantiser mistakes for a fused bias —
        and then fails at run time because the bias has 2 elements while the
        MatMul produces 1 column. Being explicit keeps the model quantisable,
        which is the whole point of Phase 6. See decisions.md D-031.
        """
        return self.projection(pooled).expand(-1, self.cut_points.shape[0]) + self.cut_points

    @staticmethod
    def to_class_logits(cumulative: torch.Tensor) -> torch.Tensor:
        """Convert cumulative logits to per-class logits over GREEN/YELLOW/RED.

        P(GREEN)  = 1 - P(>=YELLOW)
        P(YELLOW) = P(>=YELLOW) - P(>=RED)
        P(RED)    = P(>=RED)

        Probabilities are clamped before the log because the middle class can go
        slightly negative from floating-point error when the two cumulative
        probabilities are nearly equal.
        """
        cumulative_probs = torch.sigmoid(cumulative)
        at_least_yellow = cumulative_probs[:, 0]
        at_least_red = cumulative_probs[:, 1]

        probabilities = torch.stack(
            [
                1.0 - at_least_yellow,
                at_least_yellow - at_least_red,
                at_least_red,
            ],
            dim=1,
        ).clamp_min(1e-8)
        return torch.log(probabilities)


class EvidentialHead(nn.Module):
    """Dirichlet evidential head — the alternative uncertainty source.

    `softplus` gives non-negative evidence per class and alpha = evidence + 1
    parameterises a Dirichlet. Total evidence is low when the model has not seen
    anything like this input, which distinguishes "genuinely borderline" from
    "out of distribution" — a distinction a softmax cannot make and one that
    matters when the input is a language the training data never contained.

    Borrowed from KUTS, which uses the same construction (docs/kuts_notes.md).
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, N_CLASSES)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.projection(pooled)

    @staticmethod
    def alpha(logits: torch.Tensor) -> torch.Tensor:
        return F.softplus(logits) + 1.0

    @classmethod
    def to_class_logits(cls, logits: torch.Tensor) -> torch.Tensor:
        """Dirichlet mean, as logits. Unlike KUTS we do not use sigmoid here:
        a multi-class prediction needs outputs that sum to one."""
        alpha = cls.alpha(logits)
        return torch.log(alpha / alpha.sum(dim=1, keepdim=True))

    @classmethod
    def uncertainty(cls, logits: torch.Tensor) -> torch.Tensor:
        """Dirichlet uncertainty mass, in [0, 1]. High means "no evidence"."""
        alpha = cls.alpha(logits)
        return N_CLASSES / alpha.sum(dim=1)


def cost_sensitive_weights(
    under_triage_cost: float, over_triage_cost: float, device: torch.device
) -> torch.Tensor:
    """Per-(true, predicted) cost matrix on the GREEN/YELLOW/RED ordering.

    Cost grows with the size of the ordinal gap, and under-triage (predicting
    less urgent than the truth) is multiplied by a larger constant than
    over-triage. The ratio is a config value, not a constant buried here,
    because it is the single knob that trades missed REDs against unnecessary
    referrals — and that trade is a clinical and operational decision, not an
    engineering one.
    """
    costs = torch.zeros(N_CLASSES, N_CLASSES, device=device)
    for true_rank in range(N_CLASSES):
        for predicted_rank in range(N_CLASSES):
            gap = predicted_rank - true_rank
            if gap < 0:
                costs[true_rank, predicted_rank] = under_triage_cost * abs(gap)
            elif gap > 0:
                costs[true_rank, predicted_rank] = over_triage_cost * gap
    return costs


def cost_sensitive_loss(
    class_logits: torch.Tensor, targets: torch.Tensor, costs: torch.Tensor
) -> torch.Tensor:
    """Expected cost under the predicted distribution, plus the usual NLL.

    The NLL term keeps the model calibrated on the true class; the expected-cost
    term pushes probability mass away from dangerous mistakes. Using expected
    cost rather than the cost of the argmax keeps the objective differentiable.
    """
    log_probabilities = F.log_softmax(class_logits, dim=1)
    negative_log_likelihood = F.nll_loss(log_probabilities, targets)
    expected_cost = (log_probabilities.exp() * costs[targets]).sum(dim=1).mean()
    return negative_log_likelihood + expected_cost
