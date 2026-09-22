"""Simple baselines, built before any fancy model so the fancy model has
something honest to beat.

Both baselines read exactly the text the real model will read — the output of
`build_patient_prompt` — so the with-vitals / without-vitals comparison is the
same ablation throughout, not a different one reimplemented here.

A note on how vitals enter the TF-IDF baseline: they arrive as *text*
("heart rate 110 bpm"), so 110 is a token, not a number. That is a weak
representation and it will understate how much vitals help. It is deliberate.
The alternative — dense numeric features — needs a value for every missing
vital, which means either imputation (forbidden by Hard Rule 7) or clinical
binning thresholds that no clinician has signed off yet. A baseline that
understates its own advantage is the safe direction to be wrong in: it makes
RQ1's "how much is lost without vitals" a conservative estimate rather than an
inflated one. See decisions.md D-011.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from gramsaathi.core.labels import Colour
from gramsaathi.data.prompts import build_patient_prompt
from gramsaathi.data.schema import PatientRecord


@dataclass(frozen=True)
class Prediction:
    """A predicted colour with the confidence behind it."""

    colour: Colour
    confidence: float


@runtime_checkable
class Baseline(Protocol):
    """Minimal interface every baseline and, later, every model satisfies."""

    name: str

    def fit(self, records: list[PatientRecord], use_vitals: bool) -> None: ...

    def predict(self, records: list[PatientRecord], use_vitals: bool) -> list[Prediction]: ...


def labelled_only(records: list[PatientRecord]) -> list[PatientRecord]:
    """Drop records with no usable label.

    The MIMIC demo has 15 of these. They must never reach training or metrics —
    `build_dataset.py` warns about them, and this is where they are removed.
    """
    return [r for r in records if r.colour is not None]


def texts_for(records: list[PatientRecord], use_vitals: bool) -> list[str]:
    return [build_patient_prompt(r, use_vitals=use_vitals) for r in records]


def colours_of(records: list[PatientRecord]) -> list[Colour]:
    missing = [r.record_id for r in records if r.colour is None]
    if missing:
        raise ValueError(f"unlabelled records reached the model: {missing[:5]}")
    return [r.colour for r in records]  # type: ignore[misc]


class MajorityClassBaseline:
    """Always predicts the most common training colour.

    The floor every other model must clear. It matters more than it looks on
    skewed data: on the MIMIC demo, 52% of records are RED, so this scores 52%
    accuracy and — because it predicts RED for everyone — a *perfect* RED
    sensitivity of 1.0. That is precisely why `missed_red_rate` alone is not a
    sufficient headline, and why `over_referral_rate` is reported beside it.
    """

    def __init__(self) -> None:
        self.name = "majority"
        self._colour: Colour | None = None
        self._share: float = 0.0

    def fit(self, records: list[PatientRecord], use_vitals: bool = False) -> None:
        colours = colours_of(labelled_only(records))
        if not colours:
            raise ValueError("no labelled records to fit on")
        counts = Counter(colours)
        # Ties broken by severity order so the tie-break is deterministic and
        # errs toward caution rather than depending on dict insertion order.
        self._colour = max(counts, key=lambda c: (counts[c], c is Colour.RED, c is Colour.YELLOW))
        self._share = counts[self._colour] / len(colours)

    def predict(self, records: list[PatientRecord], use_vitals: bool = False) -> list[Prediction]:
        if self._colour is None:
            raise RuntimeError("fit() must be called before predict()")
        return [Prediction(self._colour, self._share) for _ in records]


class TfidfLogisticBaseline:
    """TF-IDF over the prompt text, then multinomial logistic regression.

    `class_weight="balanced"` because the data is severely skewed and an
    unweighted fit on the MIMIC demo would simply learn to say RED. Balancing is
    not the same as the cost-sensitive loss of Phase 4 — that one will weight
    under-triage above over-triage, which balancing does not do — but it stops
    the baseline degenerating into the majority classifier.
    """

    def __init__(self, seed: int = 42, max_features: int = 20_000) -> None:
        self.name = "tfidf_logreg"
        self.seed = seed
        self.max_features = max_features
        self._pipeline: Pipeline | None = None
        self._classes: list[Colour] = []

    def _build(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        # Word and character n-grams: chief complaints are terse
                        # and abbreviated ("SOB", "CP"), and character n-grams
                        # degrade more gracefully on Hinglish spelling variation
                        # than words alone once real field text arrives.
                        analyzer="word",
                        ngram_range=(1, 2),
                        max_features=self.max_features,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "logreg",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(self, records: list[PatientRecord], use_vitals: bool = False) -> None:
        labelled = labelled_only(records)
        if not labelled:
            raise ValueError("no labelled records to fit on")
        colours = colours_of(labelled)
        if len(set(colours)) < 2:
            raise ValueError(
                f"training split contains only {set(c.value for c in colours)} — "
                "logistic regression needs at least two classes"
            )
        self._pipeline = self._build()
        self._pipeline.fit(texts_for(labelled, use_vitals), [c.value for c in colours])
        self._classes = [Colour(c) for c in self._pipeline.classes_]

    def predict(self, records: list[PatientRecord], use_vitals: bool = False) -> list[Prediction]:
        if self._pipeline is None:
            raise RuntimeError("fit() must be called before predict()")
        probabilities = self._pipeline.predict_proba(texts_for(records, use_vitals))
        return [
            Prediction(self._classes[int(np.argmax(row))], float(np.max(row)))
            for row in probabilities
        ]

    def predict_proba(self, records: list[PatientRecord], use_vitals: bool = False) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("fit() must be called before predict()")
        return self._pipeline.predict_proba(texts_for(records, use_vitals))


BASELINES: dict[str, type] = {
    "majority": MajorityClassBaseline,
    "tfidf_logreg": TfidfLogisticBaseline,
}


def build_baseline(name: str, seed: int = 42) -> Baseline:
    """Construct a baseline by name, as referenced in an experiment config."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; available: {sorted(BASELINES)}")
    cls = BASELINES[name]
    return cls(seed=seed) if cls is TfidfLogisticBaseline else cls()
