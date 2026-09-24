"""Training loop for the screening model.

Sized for a laptop: small batches with gradient accumulation, automatic device
selection (CUDA -> MPS -> CPU). Everything is seeded and every run records its
config so a result can be reproduced.

Model selection is on **validation** loss. The test split is never loaded here —
there is no parameter through which it could arrive (Hard Rule 8).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gramsaathi.core.calibrate import Calibration, fit_on_validation
from gramsaathi.core.labels import rank
from gramsaathi.data.schema import PatientRecord
from gramsaathi.model.device import describe_device, select_device
from gramsaathi.model.encoder import ModelConfig, TriageModel
from gramsaathi.model.heads import cost_sensitive_loss, cost_sensitive_weights


def set_seeds(seed: int) -> None:
    """Seed every source of randomness we use.

    Without this a rerun gives different numbers and no result is reproducible —
    the exact failure we criticised KUTS for (docs/kuts_notes.md).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PromptDataset(Dataset):
    """Prompts and integer labels, tokenised on demand."""

    def __init__(
        self, prompts: list[str], labels: list[int], tokenizer: Any, max_length: int
    ) -> None:
        if len(prompts) != len(labels):
            raise ValueError(f"{len(prompts)} prompts but {len(labels)} labels")
        self.prompts = prompts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.prompts[index],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
        }


def labels_for(records: list[PatientRecord]) -> list[int]:
    """Colour -> ordinal rank. Unlabelled records must be filtered before here."""
    missing = [r.record_id for r in records if r.colour is None]
    if missing:
        raise ValueError(f"unlabelled records reached training: {missing[:5]}")
    return [rank(r.colour) for r in records]  # type: ignore[arg-type]


@dataclass
class TrainingReport:
    """What happened during training. Logged with the model."""

    config: dict
    device: str
    n_train: int
    n_val: int
    epochs_run: int
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_epoch: int = -1
    calibration: Calibration | None = None
    notes: list[str] = field(default_factory=list)


@torch.no_grad()
def collect_logits(
    model: TriageModel, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader and return (logits, labels)."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(batch["label"].numpy())
    if not all_logits:
        return np.empty((0, 3)), np.empty((0,), dtype=int)
    return np.concatenate(all_logits), np.concatenate(all_labels)


def train(
    model: TriageModel,
    tokenizer: Any,
    train_prompts: list[str],
    train_labels: list[int],
    val_prompts: list[str],
    val_labels: list[int],
    config: ModelConfig,
    device: torch.device | None = None,
    output_dir: Path | None = None,
) -> TrainingReport:
    """Fine-tune the model, then calibrate on validation.

    Note the order: the model is selected on validation loss, *then* the
    temperature and GREY threshold are fitted on that same validation split.
    Test is untouched throughout.
    """
    set_seeds(config.seed)
    device = device or select_device()
    model = model.to(device)

    report = TrainingReport(
        config=asdict(config),
        device=describe_device(device),
        n_train=len(train_prompts),
        n_val=len(val_prompts),
        epochs_run=0,
    )

    if len(set(train_labels)) < 2:
        report.notes.append(
            f"training split has only class(es) {sorted(set(train_labels))} — nothing to learn"
        )
        return report

    train_loader = DataLoader(
        PromptDataset(train_prompts, train_labels, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(
        PromptDataset(val_prompts, val_labels, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=False,
    )

    costs = cost_sensitive_weights(config.under_triage_cost, config.over_triage_cost, device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        optimiser.zero_grad()

        for step, batch in enumerate(train_loader):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = cost_sensitive_loss(logits, batch["label"].to(device), costs)
            # Scale so accumulated gradients match a single large batch.
            (loss / config.gradient_accumulation_steps).backward()

            if (step + 1) % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                optimiser.zero_grad()
            running += float(loss.detach())

        # Flush any gradients left over from a partial accumulation window.
        optimiser.step()
        optimiser.zero_grad()

        train_loss = running / max(len(train_loader), 1)

        val_logits, val_label_array = collect_logits(model, val_loader, device)
        val_loss = (
            float(
                cost_sensitive_loss(
                    torch.tensor(val_logits, device=device),
                    torch.tensor(val_label_array, device=device, dtype=torch.long),
                    costs,
                ).detach()
            )
            if len(val_logits)
            else float("nan")
        )

        report.train_losses.append(train_loss)
        report.val_losses.append(val_loss)
        report.epochs_run = epoch + 1
        print(f"  epoch {epoch + 1}/{config.epochs}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            report.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibrate on validation, using the selected model's outputs.
    val_logits, val_label_array = collect_logits(model, val_loader, device)
    if len(val_logits):
        report.calibration = fit_on_validation(
            val_logits,
            val_label_array,
            target_red_sensitivity=config.target_red_sensitivity,
            max_abstention=config.max_abstention,
        )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_dir / "model.pt")

    return report
