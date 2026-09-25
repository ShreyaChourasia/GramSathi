"""The screening model: a text encoder plus an ordinal or evidential head.

This is the only place `from_pretrained` is called, which is why it lives
outside `gramsaathi.core` (Hard Rule 1, enforced by tests/test_architecture.py).

Offline by default. `local_files_only=True` unless explicitly overridden, so a
cache miss raises instead of quietly downloading 700 MB in the middle of a
screening run. Downloading is a deliberate, separate act — see
`scripts/fetch_model.py`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from torch import nn

from gramsaathi.model.device import select_device
from gramsaathi.model.heads import N_CLASSES, CoralHead, EvidentialHead

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "model.yaml"

HeadKind = Literal["coral", "evidential"]

# Verified to exist on huggingface.co on 2026-09-24.
KNOWN_ENCODERS: dict[str, str] = {
    "muril": "google/muril-base-cased",
    "indicbert": "ai4bharat/indic-bert",
    "biobert": "dmis-lab/biobert-v1.1",
}


@dataclass(frozen=True)
class ModelConfig:
    """Everything that defines a trainable model. Logged with every result."""

    encoder: str = "google/muril-base-cased"
    head: HeadKind = "coral"
    max_length: int = 256
    dropout: float = 0.1
    seed: int = 42
    under_triage_cost: float = 4.0
    over_triage_cost: float = 1.0
    learning_rate: float = 2e-5
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    epochs: int = 3
    target_red_sensitivity: float = 0.95
    max_abstention: float = 0.5

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> ModelConfig:
        raw: dict[str, Any] = yaml.safe_load((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
        encoder = raw.get("encoder", cls.encoder)
        known = {k: v for k, v in KNOWN_ENCODERS.items()}
        return cls(
            encoder=known.get(encoder, encoder),
            head=raw.get("head", cls.head),
            max_length=int(raw.get("max_length", cls.max_length)),
            dropout=float(raw.get("dropout", cls.dropout)),
            seed=int(raw.get("seed", cls.seed)),
            under_triage_cost=float(raw.get("under_triage_cost", cls.under_triage_cost)),
            over_triage_cost=float(raw.get("over_triage_cost", cls.over_triage_cost)),
            learning_rate=float(raw.get("learning_rate", cls.learning_rate)),
            batch_size=int(raw.get("batch_size", cls.batch_size)),
            gradient_accumulation_steps=int(
                raw.get("gradient_accumulation_steps", cls.gradient_accumulation_steps)
            ),
            epochs=int(raw.get("epochs", cls.epochs)),
            target_red_sensitivity=float(
                raw.get("target_red_sensitivity", cls.target_red_sensitivity)
            ),
            max_abstention=float(raw.get("max_abstention", cls.max_abstention)),
        )


class TriageModel(nn.Module):
    """Encoder + pooling + head. Small on purpose, so Phase 6 can distil it."""

    def __init__(self, config: ModelConfig, encoder: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder
        self.dropout = nn.Dropout(config.dropout)
        self.head: nn.Module = (
            CoralHead(hidden_size) if config.head == "coral" else EvidentialHead(hidden_size)
        )

    def pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool over real tokens only.

        Mean rather than the [CLS] token because IndicBERT (ALBERT-based) and
        MuRIL differ in how much their CLS representation is trained, and mean
        pooling behaves consistently across all three encoders in the config.
        Padding is excluded, or short prompts would be diluted by pad vectors.
        """
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-class logits over GREEN, YELLOW, RED."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(self.pool(outputs.last_hidden_state, attention_mask))
        raw = self.head(pooled)
        return type(self.head).to_class_logits(raw)


def build_model(config: ModelConfig, *, local_files_only: bool = True) -> tuple[TriageModel, Any]:
    """Load the encoder and tokenizer, and wrap them in a TriageModel.

    Imports transformers lazily so that importing `gramsaathi.model` — which
    `tests/test_architecture.py` does — does not pull in the whole library.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.encoder, local_files_only=local_files_only)
    encoder = AutoModel.from_pretrained(config.encoder, local_files_only=local_files_only)
    hidden_size = encoder.config.hidden_size

    torch.manual_seed(config.seed)
    return TriageModel(config, encoder, hidden_size), tokenizer


class TransformerPredictor:
    """Adapts a trained TriageModel to the core's `Predictor` protocol.

    Always runs in eval mode under `torch.no_grad()`, so dropout is off and the
    same prompt always produces the same logits — the determinism Hard Rule 1
    requires of the core.
    """

    def __init__(
        self,
        model: TriageModel,
        tokenizer: Any,
        device: torch.device | None = None,
        max_length: int | None = None,
    ) -> None:
        self.device = device or select_device()
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length or model.config.max_length

    @torch.no_grad()
    def predict_logits(self, prompts: list[str]) -> np.ndarray:
        batch = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(batch["input_ids"], batch["attention_mask"])
        return logits.detach().float().cpu().numpy()


class StubPredictor:
    """A deterministic fake predictor, for tests and pipeline checks.

    Exists so the whole screening path can be exercised without downloading a
    700 MB encoder. It derives logits from a hash of the prompt: meaningless
    clinically, perfectly reproducible, and enough to prove the plumbing —
    calibration, override, abstention — behaves correctly.

    Never use it for a reported metric. `is_stub` is checked by `screen.py`'s
    callers and printed in every report that uses it.
    """

    is_stub = True

    def __init__(self, seed: int = 42, bias: tuple[float, float, float] | None = None) -> None:
        self.seed = seed
        self.bias = np.asarray(bias if bias is not None else (0.0, 0.0, 0.0), dtype=float)

    def predict_logits(self, prompts: list[str]) -> np.ndarray:
        rows = []
        for prompt in prompts:
            # sha256, NOT hash(): Python salts string hashing per process, so
            # hash() would give different logits on every run and the "stub" would
            # be a source of flakiness rather than a fixture. Same reason
            # data/splits.py hashes explicitly.
            digest = hashlib.sha256(f"{self.seed}:{prompt}".encode()).digest()
            seed = int.from_bytes(digest[:8], "big") % (2**32)
            rows.append(np.random.default_rng(seed).normal(size=N_CLASSES) + self.bias)
        return np.asarray(rows, dtype=float)
