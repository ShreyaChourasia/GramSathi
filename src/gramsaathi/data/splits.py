"""Patient-grouped train/validation/test splits.

The one property that must hold: **no patient appears in two splits.** If the
same person's encounters land in both train and test, the model can memorise
that person and the test score becomes a lie. MIMIC patients often have several
ED stays, so a naive row-level split would leak.

A temporal split is added once full MIMIC-IV-ED arrives — see decisions.md D-004.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from gramsaathi.data.schema import PatientRecord

SplitName = Literal["train", "val", "test"]

DEFAULT_FRACTIONS: dict[SplitName, float] = {"train": 0.7, "val": 0.15, "test": 0.15}


@dataclass(frozen=True)
class SplitResult:
    """Records grouped into the three splits, plus a report for the data card."""

    train: list[PatientRecord]
    val: list[PatientRecord]
    test: list[PatientRecord]

    def as_dict(self) -> dict[SplitName, list[PatientRecord]]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def summary(self) -> dict[str, dict[str, int]]:
        """Per-split record count, patient count and colour distribution."""
        out: dict[str, dict[str, int]] = {}
        for name, records in self.as_dict().items():
            counts = Counter(r.colour.value if r.colour else "UNLABELLED" for r in records)
            out[name] = {
                "n_records": len(records),
                "n_patients": len({r.patient_id for r in records}),
                **{k: counts[k] for k in sorted(counts)},
            }
        return out


def _patient_hash(patient_id: str, seed: int) -> float:
    """Map a patient id to a stable number in [0, 1).

    Hashing rather than shuffling, for two reasons. It is reproducible across
    Python versions and machines (`hash()` is salted per process, so it is not).
    And it is *stable as data grows*: adding new patients never moves an
    existing patient into a different split, so a model evaluated last month is
    still being evaluated on the same held-out people this month.
    """
    digest = hashlib.sha256(f"{seed}:{patient_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_by_patient(
    records: list[PatientRecord],
    seed: int = 42,
    fractions: dict[SplitName, float] | None = None,
) -> SplitResult:
    """Split records into train/val/test, grouping every patient into one split."""
    fracs = fractions or DEFAULT_FRACTIONS
    total = sum(fracs.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1.0, got {total}")

    train_cut = fracs["train"]
    val_cut = train_cut + fracs["val"]

    buckets: dict[SplitName, list[PatientRecord]] = {"train": [], "val": [], "test": []}
    for record in records:
        position = _patient_hash(record.patient_id, seed)
        name: SplitName = (
            "train" if position < train_cut else "val" if position < val_cut else "test"
        )
        buckets[name].append(record)

    # Deterministic within-split order, so downstream batching is reproducible.
    for records_in_split in buckets.values():
        records_in_split.sort(key=lambda r: r.record_id)

    return SplitResult(train=buckets["train"], val=buckets["val"], test=buckets["test"])


def assert_no_patient_leak(result: SplitResult) -> None:
    """Raise if any patient appears in more than one split.

    Called by `scripts/build_dataset.py` every time it runs, not just in tests,
    so a leak cannot reach disk even if someone changes the splitter later.
    """
    sets = {name: {r.patient_id for r in rs} for name, rs in result.as_dict().items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"patient leak: {len(overlap)} patient(s) in both {a} and {b}, e.g. {sample}"
            )
