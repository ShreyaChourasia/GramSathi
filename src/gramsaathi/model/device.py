"""Pick the best available torch device: CUDA, then Apple MPS, then CPU."""

from __future__ import annotations

import torch


def select_device(preference: str = "auto") -> torch.device:
    """Return the device to train and run on.

    Order is CUDA -> MPS -> CPU. On this project's development machine (Apple
    Silicon) that means MPS, which is why the training loop uses small batches
    and gradient accumulation rather than assuming a datacentre GPU.
    """
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "mps (Apple Silicon)"
    return "cpu"
