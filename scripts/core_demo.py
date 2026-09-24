#!/usr/bin/env python3
"""Show what the deterministic core sees in a piece of text.

Usage:
    uv run python scripts/core_demo.py "Papa ke seene mein dard hai" --patient father --age 58
    uv run python scripts/core_demo.py --stress      # score evalsets/negation_stress.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gramsaathi.core.assertion import (  # noqa: E402
    Assertion,
    AssertionEngine,
    PatientContext,
)
from gramsaathi.core.knowledge import (  # noqa: E402
    highest_level,
    knowledge_sentences,
    match_rules,
)
from gramsaathi.core.labels import Colour  # noqa: E402
from gramsaathi.core.override import apply_override  # noqa: E402

STRESS_SET = REPO_ROOT / "evalsets" / "negation_stress.csv"
RULE = "-" * 72

ICON = {
    Assertion.ASSERTED: "[+]",
    Assertion.NEGATED: "[-]",
    Assertion.HYPOTHETICAL: "[?]",
    Assertion.HISTORICAL: "[<]",
    Assertion.OTHER_PERSON: "[o]",
}


def explain(text: str, patient: PatientContext, engine: AssertionEngine) -> None:
    print(f"\nTEXT     {text!r}")
    print(
        f"PATIENT  relation={patient.relation} age={patient.age_years} pregnant={patient.pregnant}"
    )

    concepts = engine.analyse(text, patient)
    print(f"\nCONCEPTS ({len(concepts)})")
    print(RULE)
    if not concepts:
        print("  (none found)")
    for concept in concepts:
        trigger = f"  trigger={concept.trigger!r}" if concept.trigger else ""
        print(
            f"  {ICON[concept.assertion]} {concept.concept_id:<24}"
            f"{concept.assertion.value:<14} via={concept.via}{trigger}"
        )
        print(f"      matched text: {concept.text!r}")

    matches = match_rules(concepts, patient)
    print(f"\nDANGER-SIGN RULES ({len(matches)})")
    print(RULE)
    if not matches:
        print("  (no rule matched)")
    for match in matches:
        print(f"  {match.rule.id}  {match.level.value:<7} {match.rule.name}")
        print(f"      fired by: {', '.join(match.matched_concepts)}")

    sentences = knowledge_sentences(matches)
    print(f"\nKNOWLEDGE PROMPT ({len(sentences)} sentence(s))")
    print(RULE)
    for sentence in sentences:
        print(f"  - {sentence}")
    if not sentences:
        print("  (empty — no rule fired, so no guidance is added)")

    print("\nOVERRIDE")
    print(RULE)
    baseline = Colour.GREEN
    result = apply_override(baseline, matches)
    print(f"  model level (placeholder until Phase 4): {baseline.value}")
    print(f"  after danger-sign override:              {result.level.value}")
    print(f"  {result.explanation}")
    print(f"\n  highest matched rule level: {highest_level(matches)}")
    print("\n  NOTE: all clinical rules are DRAFT, pending clinician sign-off.")


def score_stress_set(engine: AssertionEngine, path: Path = STRESS_SET) -> int:
    """Score the negation stress set and print accuracy per language."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_language: dict[str, list[bool]] = defaultdict(list)
    failures: list[tuple[str, str, str, str]] = []

    for row in rows:
        patient = PatientContext(
            relation=row["patient_relation"],
            age_years=int(row["patient_age"]) if row["patient_age"] else None,
        )
        concepts = engine.analyse(row["text"], patient)
        found = [c for c in concepts if c.concept_id == row["concept_id"]]

        actual = found[0].assertion.value if found else "NOT_DETECTED"
        correct = actual == row["expected_assertion"]

        by_language[row["language"]].append(correct)
        if not correct:
            failures.append((row["id"], row["text"], row["expected_assertion"], actual))

    print("\nNEGATION STRESS SET")
    print(RULE)
    print(f"  {'language':<12}{'correct':>10}{'total':>8}{'accuracy':>11}")
    for language in sorted(by_language):
        results = by_language[language]
        hits = sum(results)
        print(f"  {language:<12}{hits:>10}{len(results):>8}{hits / len(results):>11.1%}")

    total = [r for results in by_language.values() for r in results]
    print(f"  {'ALL':<12}{sum(total):>10}{len(total):>8}{sum(total) / len(total):>11.1%}")

    if failures:
        print(f"\nFAILURES ({len(failures)})")
        print(RULE)
        for item_id, text, expected, actual in failures:
            print(f"  {item_id}  expected {expected:<13} got {actual:<13} {text!r}")

    print(
        "\n  NOTE: these items were drafted by the AI assistant, not a native speaker."
        "\n  They catch regressions. They are NOT a real-world accuracy measurement."
        "\n  See evalsets/README.md."
    )
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="text to analyse")
    parser.add_argument("--patient", default="self", help="patient's relation to the speaker")
    parser.add_argument("--age", type=int, default=None)
    parser.add_argument("--pregnant", action="store_true")
    parser.add_argument("--stress", action="store_true", help="score the negation stress set")
    args = parser.parse_args()

    engine = AssertionEngine()

    if args.stress:
        return score_stress_set(engine)

    if not args.text:
        parser.error("give some text, or pass --stress")

    explain(
        args.text,
        PatientContext(
            relation=args.patient,
            age_years=args.age,
            pregnant=True if args.pregnant else None,
        ),
        engine,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
