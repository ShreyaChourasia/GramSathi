"""Find symptom concepts in free text using a transparent lexicon.

A lexicon matcher rather than a learned model, on purpose. Three reasons:

1. **It is auditable.** A clinician can read exactly why a concept fired. A
   model that "just knows" cannot be signed off.
2. **A miss is a one-line fix.** Hinglish has no fixed spelling, so coverage
   gaps are inevitable. Adding a spelling to a YAML file is something a
   reviewer can do; retraining is not.
3. **It is deterministic and offline** — Hard Rule 1. No network, no model
   download: the pipeline is `spacy.blank("xx")`, a tokenizer only.

Matching is case-insensitive and longest-match-wins, so "seene mein bhaaripan"
beats a bare "bhaaripan" when both are present.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import spacy
import yaml
from spacy.language import Language
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEXICON = REPO_ROOT / "configs" / "symptom_lexicon.yaml"

# Which language each surface form came from, for per-language error reporting.
LANGUAGE_KEYS: tuple[str, ...] = ("en", "hi", "hi_latn")


@dataclass(frozen=True)
class ConceptDefinition:
    """One canonical concept and every way it might be written."""

    id: str
    name: str
    status: str
    source: str
    forms: dict[str, list[str]]
    note: str = ""

    def all_forms(self) -> list[tuple[str, str]]:
        """(surface form, language) pairs, in declared order."""
        return [(form, lang) for lang in LANGUAGE_KEYS for form in self.forms.get(lang, [])]


@dataclass(frozen=True)
class CompositeDefinition:
    """A concept that fires when a body site and a sensation co-occur nearby.

    Contiguous phrases cannot cope with real speech: "seene mein SUBAH SE
    bhaaripan" puts two words between the site and the sensation. Enumerating
    every possible interposition is hopeless; a proximity window is not.
    """

    id: str
    name: str
    status: str
    source: str
    max_gap_tokens: int
    site: dict[str, list[str]]
    sensation: dict[str, list[str]]

    def site_forms(self) -> list[tuple[str, str]]:
        return [(f, lang) for lang in LANGUAGE_KEYS for f in self.site.get(lang, [])]

    def sensation_forms(self) -> list[tuple[str, str]]:
        return [(f, lang) for lang in LANGUAGE_KEYS for f in self.sensation.get(lang, [])]


@dataclass(frozen=True)
class ConceptMatch:
    """A concept found in the text, with the span that produced it."""

    concept_id: str
    text: str
    start_char: int
    end_char: int
    language: str
    via: str = "phrase"  # "phrase" or "site+sensation"

    def __len__(self) -> int:
        return self.end_char - self.start_char


def _read_lexicon(path: Path | None) -> dict[str, Any]:
    return yaml.safe_load((path or DEFAULT_LEXICON).read_text(encoding="utf-8"))


def load_composites(path: Path | None = None) -> list[CompositeDefinition]:
    """Read the composite (site + sensation) concepts from YAML."""
    raw = _read_lexicon(path)
    return [
        CompositeDefinition(
            id=entry["id"],
            name=entry["name"],
            status=entry.get("status", "draft_needs_clinician_signoff"),
            source=entry.get("source", "TODO"),
            max_gap_tokens=int(entry.get("max_gap_tokens", 5)),
            site=entry.get("site", {}),
            sensation=entry.get("sensation", {}),
        )
        for entry in raw.get("composite_concepts", [])
    ]


def load_lexicon(path: Path | None = None) -> list[ConceptDefinition]:
    """Read the symptom lexicon from YAML."""
    raw = _read_lexicon(path)
    return [
        ConceptDefinition(
            id=entry["id"],
            name=entry["name"],
            status=entry.get("status", "draft_needs_clinician_signoff"),
            source=entry.get("source", "TODO"),
            forms=entry.get("forms", {}),
            note=entry.get("note", ""),
        )
        for entry in raw["concepts"]
    ]


def build_nlp() -> Language:
    """A blank multilingual pipeline: tokenizer + sentence splitter, nothing else.

    `spacy.blank("xx")` needs no downloaded model, which keeps the core offline
    and keeps Phase 6's on-phone footprint small. Its tokenizer splits on
    whitespace and punctuation, which is right for Devanagari and for
    Latin-script Hinglish alike. The sentencizer is required because ConText
    scopes modifiers to a sentence (Phase 3, core/assertion.py).
    """
    nlp = spacy.blank("xx")
    nlp.add_pipe("sentencizer")
    return nlp


class ConceptMatcher:
    """Finds lexicon concepts in text. Deterministic; safe to reuse."""

    def __init__(
        self,
        lexicon: list[ConceptDefinition] | None = None,
        composites: list[CompositeDefinition] | None = None,
    ) -> None:
        self.definitions = lexicon if lexicon is not None else load_lexicon()
        self.composites = composites if composites is not None else load_composites()
        self.by_id = {d.id: d for d in self.definitions}
        self.nlp = build_nlp()

        # attr="LOWER" makes matching case-insensitive without mutating the text,
        # so reported character offsets still point into the original string.
        self._matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self._form_language: dict[tuple[str, str], str] = {}

        for definition in self.definitions:
            patterns = []
            for form, language in definition.all_forms():
                patterns.append(self.nlp.make_doc(form))
                self._form_language[(definition.id, form.lower())] = language
            if patterns:
                self._matcher.add(definition.id, patterns)

        # Site and sensation vocabularies for the composite rules, kept in a
        # separate matcher so a site word alone can never be reported as a
        # concept on its own.
        self._parts = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self._part_language: dict[str, str] = {}
        for composite in self.composites:
            for role, forms in (
                ("site", composite.site_forms()),
                ("sensation", composite.sensation_forms()),
            ):
                key = f"{composite.id}::{role}"
                self._parts.add(key, [self.nlp.make_doc(f) for f, _ in forms])
                for form, language in forms:
                    self._part_language[form.lower()] = language

    def __call__(self, text: str) -> list[ConceptMatch]:
        return self.find(text)

    def find(self, text: str) -> list[ConceptMatch]:
        """Return non-overlapping concept matches, ordered by position."""
        return self.find_in_doc(self.nlp(text))

    def find_in_doc(self, doc: Doc) -> list[ConceptMatch]:
        """Same, for a Doc already built — used by the assertion layer."""
        return self._resolve(doc, self._raw_matches(doc) + self._composite_matches(doc))

    def _composite_matches(self, doc: Doc) -> list[ConceptMatch]:
        """Fire a composite when its site and sensation are close enough.

        Both orders are accepted ("seene mein dard" and "dard seene mein"), and
        the reported span runs from whichever came first to whichever came
        second, so the evidence shown to a reviewer includes everything in
        between.
        """
        found: dict[str, list[tuple[int, int, str]]] = {}
        for match_id, start, end in self._parts(doc):
            key = self.nlp.vocab.strings[match_id]
            found.setdefault(key, []).append((start, end, doc[start:end].text.lower()))

        # Each sensation attaches to its NEAREST site, across all composites.
        #
        # Without this, "pet mein dard hai lekin seena theek hai" (pain in the
        # abdomen, chest is fine) fires chest_pain, because "dard" happens to
        # sit within the window of "seena". Nearest-site assignment gives the
        # sensation to "pet mein", which is where it belongs.
        sensations: list[tuple[int, int, str]] = []
        sites: list[tuple[int, int, str, str]] = []  # start, end, composite id, text
        for composite in self.composites:
            for start, end, text in found.get(f"{composite.id}::site", []):
                sites.append((start, end, composite.id, text))
            for start, end, text in found.get(f"{composite.id}::sensation", []):
                sensations.append((start, end, text))

        max_gap = {c.id: c.max_gap_tokens for c in self.composites}
        matches: list[ConceptMatch] = []
        seen: set[tuple[str, int, int]] = set()

        for n_start, n_end, _ in sensations:
            scored = [
                (
                    (s_start - n_end if s_start >= n_end else n_start - s_end),
                    s_start,
                    s_end,
                    composite_id,
                    s_text,
                )
                for s_start, s_end, composite_id, s_text in sites
            ]
            reachable = [entry for entry in scored if 0 <= entry[0] <= max_gap[entry[3]]]
            if not reachable:
                continue
            # Nearest wins; ties broken by earlier position then id, so the
            # result never depends on iteration order.
            gap, s_start, s_end, composite_id, s_text = min(
                reachable, key=lambda e: (e[0], e[1], e[3])
            )
            span = doc[min(s_start, n_start) : max(s_end, n_end)]
            key = (composite_id, span.start_char, span.end_char)
            if key in seen:
                continue
            seen.add(key)
            matches.append(
                ConceptMatch(
                    concept_id=composite_id,
                    text=span.text,
                    start_char=span.start_char,
                    end_char=span.end_char,
                    language=self._part_language.get(s_text, "unknown"),
                    via="site+sensation",
                )
            )
        return matches

    def _raw_matches(self, doc: Doc) -> list[ConceptMatch]:
        matches: list[ConceptMatch] = []
        for match_id, start, end in self._matcher(doc):
            span = doc[start:end]
            concept_id = self.nlp.vocab.strings[match_id]
            matches.append(
                ConceptMatch(
                    concept_id=concept_id,
                    text=span.text,
                    start_char=span.start_char,
                    end_char=span.end_char,
                    language=self._form_language.get((concept_id, span.text.lower()), "unknown"),
                )
            )
        return matches

    @staticmethod
    def _resolve(doc: Doc, matches: list[ConceptMatch]) -> list[ConceptMatch]:
        """Longest match wins; ties broken deterministically by concept id.

        Without this, "seene mein bhaaripan" and a hypothetical bare
        "bhaaripan" would both fire and the same symptom would be counted
        twice — which could make a rule requiring two distinct concepts match
        on one.
        """
        # Phrase matches win ties against composites: they are the more
        # specific evidence, and a reviewer reading the output should see the
        # exact phrase rather than a window.
        ordered = sorted(
            matches, key=lambda m: (-len(m), m.via != "phrase", m.start_char, m.concept_id)
        )
        kept: list[ConceptMatch] = []
        for match in ordered:
            if any(match.start_char < k.end_char and k.start_char < match.end_char for k in kept):
                continue
            kept.append(match)
        return sorted(kept, key=lambda m: (m.start_char, m.concept_id))


@lru_cache(maxsize=1)
def default_matcher() -> ConceptMatcher:
    """Shared matcher built from the default lexicon. Cached — building the
    PhraseMatcher over ~280 forms is not free and the result is immutable."""
    return ConceptMatcher()
