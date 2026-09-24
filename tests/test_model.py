"""Heads, losses, device selection and config — the torch side."""

from __future__ import annotations

import pytest
import torch

from gramsaathi.model.device import describe_device, select_device
from gramsaathi.model.encoder import KNOWN_ENCODERS, ModelConfig, StubPredictor
from gramsaathi.model.heads import (
    N_CLASSES,
    CoralHead,
    EvidentialHead,
    cost_sensitive_loss,
    cost_sensitive_weights,
)

# --- device ---------------------------------------------------------------


def test_device_selection_returns_something_usable() -> None:
    device = select_device()
    assert device.type in {"cuda", "mps", "cpu"}
    assert describe_device(device)


def test_device_preference_is_honoured() -> None:
    assert select_device("cpu").type == "cpu"


# --- CORAL head -----------------------------------------------------------


def test_coral_produces_a_valid_distribution() -> None:
    torch.manual_seed(0)
    head = CoralHead(16)
    with torch.no_grad():
        logits = head.to_class_logits(head(torch.randn(8, 16)))
    assert logits.shape == (8, N_CLASSES)
    assert torch.allclose(logits.exp().sum(dim=1), torch.ones(8), atol=1e-5)


def test_coral_cumulative_probabilities_stay_ordered() -> None:
    """The property shared weights buy us: P(>=RED) can never exceed
    P(>=YELLOW). An unconstrained three-way classifier can violate this, and
    the abstention threshold and override both assume the ordering is real."""
    torch.manual_seed(1)
    head = CoralHead(16)
    with torch.no_grad():
        cumulative = torch.sigmoid(head(torch.randn(64, 16)))
    assert (cumulative[:, 0] >= cumulative[:, 1] - 1e-6).all()


def test_coral_probabilities_are_never_negative() -> None:
    """The middle class is a subtraction and can go slightly negative from
    floating-point error when the two cumulative probabilities are close."""
    torch.manual_seed(2)
    head = CoralHead(8)
    with torch.no_grad():
        assert (head.to_class_logits(head(torch.randn(256, 8))).exp() >= 0).all()


# --- evidential head ------------------------------------------------------


def test_evidential_produces_a_valid_distribution() -> None:
    torch.manual_seed(3)
    head = EvidentialHead(16)
    with torch.no_grad():
        logits = head.to_class_logits(head(torch.randn(8, 16)))
    assert torch.allclose(logits.exp().sum(dim=1), torch.ones(8), atol=1e-5)


def test_evidential_uncertainty_is_bounded() -> None:
    torch.manual_seed(4)
    head = EvidentialHead(16)
    with torch.no_grad():
        uncertainty = head.uncertainty(head(torch.randn(32, 16)))
    assert ((uncertainty > 0) & (uncertainty <= 1)).all()


def test_no_evidence_means_maximum_uncertainty() -> None:
    """The distinction a softmax cannot make: "borderline" vs "never seen
    anything like this"."""
    head = EvidentialHead(4)
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.fill_(-20.0)  # softplus(-20) ~ 0 evidence
    with torch.no_grad():
        assert float(head.uncertainty(head(torch.randn(4, 4))).mean()) == pytest.approx(
            1.0, abs=1e-3
        )


# --- cost-sensitive loss --------------------------------------------------


def test_the_cost_matrix_punishes_under_triage_harder() -> None:
    costs = cost_sensitive_weights(4.0, 1.0, torch.device("cpu"))
    red_sent_home = costs[2, 0]  # true RED, predicted GREEN
    green_referred = costs[0, 2]  # true GREEN, predicted RED
    assert red_sent_home == 8.0
    assert green_referred == 2.0
    assert red_sent_home > green_referred


def test_correct_predictions_cost_nothing() -> None:
    costs = cost_sensitive_weights(4.0, 1.0, torch.device("cpu"))
    assert torch.diagonal(costs).sum() == 0.0


def test_cost_grows_with_the_ordinal_gap() -> None:
    costs = cost_sensitive_weights(4.0, 1.0, torch.device("cpu"))
    assert costs[2, 0] > costs[2, 1]  # RED->GREEN worse than RED->YELLOW
    assert costs[0, 2] > costs[0, 1]


def test_a_dangerous_mistake_costs_more_than_a_cautious_one() -> None:
    costs = cost_sensitive_weights(4.0, 1.0, torch.device("cpu"))
    true_red = torch.tensor([2])

    with torch.no_grad():
        says_green = cost_sensitive_loss(torch.tensor([[10.0, 0.0, 0.0]]), true_red, costs)
        says_red = cost_sensitive_loss(torch.tensor([[0.0, 0.0, 10.0]]), true_red, costs)
    assert float(says_green) > float(says_red)


def test_an_equal_cost_ratio_is_symmetric() -> None:
    costs = cost_sensitive_weights(1.0, 1.0, torch.device("cpu"))
    assert torch.allclose(costs, costs.T)


def test_loss_is_differentiable() -> None:
    logits = torch.randn(4, 3, requires_grad=True)
    costs = cost_sensitive_weights(4.0, 1.0, torch.device("cpu"))
    cost_sensitive_loss(logits, torch.tensor([0, 1, 2, 1]), costs).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


# --- config ---------------------------------------------------------------


def test_shipped_config_loads_and_resolves_the_encoder() -> None:
    config = ModelConfig.from_yaml()
    assert config.encoder in KNOWN_ENCODERS.values()
    assert config.head in {"coral", "evidential"}
    assert config.under_triage_cost > config.over_triage_cost, (
        "under-triage must be weighted above over-triage"
    )


def test_all_known_encoder_ids_look_like_hub_ids() -> None:
    for name, hub_id in KNOWN_ENCODERS.items():
        assert "/" in hub_id, f"{name} -> {hub_id}"


# --- stub predictor -------------------------------------------------------


def test_stub_predictor_is_deterministic_and_marked() -> None:
    """It exists so the pipeline can be tested without a 700 MB download, and
    is flagged so its output can never be mistaken for a real result."""
    predictor = StubPredictor(seed=3)
    first = predictor.predict_logits(["a", "b"])
    assert predictor.is_stub
    assert first.shape == (2, N_CLASSES)
    for _ in range(5):
        assert (predictor.predict_logits(["a", "b"]) == first).all()


def test_stub_predictor_distinguishes_different_prompts() -> None:
    predictor = StubPredictor()
    assert not (predictor.predict_logits(["a"]) == predictor.predict_logits(["b"])).all()
