#!/usr/bin/env python3
"""Run one full screening session from the command line.

    uv run python scripts/run_session.py "Papa ke seene mein dard hai" \
        --patient father --age 58 --lat 23.40 --lon 85.45

    uv run python scripts/run_session.py "bukhar hai" --answers breathlessness=haan
    uv run python scripts/run_session.py "jaan de dungi"        # safeguarding path

Works with Ollama running and with Ollama stopped. With it stopped, the
verification step falls back to keeping the core level and says so — every other
step is deterministic and unaffected.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gramsaathi.agents.audit import AuditLog  # noqa: E402
from gramsaathi.agents.graph import AnswerSource, SessionGraph  # noqa: E402
from gramsaathi.agents.llm import OllamaClient  # noqa: E402
from gramsaathi.core.calibrate import Calibration  # noqa: E402
from gramsaathi.data.schema import PatientRecord  # noqa: E402
from gramsaathi.model.encoder import StubPredictor  # noqa: E402

RULE = "=" * 72
BAR = "-" * 72

COLOUR_ICON = {
    "RED": "[!! RED !!]",
    "YELLOW": "[ YELLOW ]",
    "GREEN": "[ GREEN ]",
    "GREY": "[ GREY ]",
}


def show_safeguarding(state) -> None:
    result = state.safeguarding
    print(f"\n{RULE}")
    print("  SAFEGUARDING PATH — NO TRIAGE COLOUR IS GIVEN")
    print(RULE)
    print(f"\n  {result.headline_en}")
    print(f"  {result.headline_hi}\n")
    for action in result.actions:
        print(f"    - {action['en']}")
        print(f"      {action['hi']}")
    print("\n  Helplines:")
    for line in result.helplines:
        print(f"    {line['name']}: {line['number']}  ({line['note']})")
    print("\n  A human must be contacted. This session does not produce a colour.")


def show_result(state, ask_language: str) -> None:
    level = state.final_level.value if state.final_level else "NONE"
    print(f"\n{RULE}")
    print(f"  RESULT: {COLOUR_ICON.get(level, level)}")
    print(RULE)

    screening = state.screening
    if screening:
        print(f"\n  {screening.reason}")
        print(f"\n  Reported:  {', '.join(screening.asserted_concepts) or '(none)'}")
        print(f"  Denied:    {', '.join(screening.denied_concepts) or '(none)'}")
        print(f"  Rules:     {', '.join(screening.matched_rules) or '(none)'}")

    if state.intake and state.intake.asked:
        print(f"\n  QUESTIONS ASKED ({state.intake.questions_used})")
        print(f"  {BAR}")
        for item in state.intake.asked:
            print(f"    Q ({item['for_rule']}): {item['question']}")
            print(f"    A: {item['answer'] or '(no answer)'} -> {item['interpreted']}")

    if state.verification:
        v = state.verification
        source = "LLM" if v.used_llm else "fallback (LLM unavailable)"
        print(f"\n  VERIFICATION [{source}]")
        print(f"  {BAR}")
        print(
            f"    core said {v.core_level.value}, agent said "
            f"{v.agent_level.value if v.agent_level else 'nothing'} -> final {v.level.value}"
        )
        if v.clamped:
            print("    !! the agent tried to LOWER the level and was blocked by the clamp")
        if v.reason:
            print(f"    reason: {v.reason}")

    if state.referral:
        r = state.referral
        print("\n  WHAT TO DO")
        print(f"  {BAR}")
        if r.call_number:
            print(f"    CALL {r.call_number} NOW")
        print(f"    {r.instruction_en}")
        print(f"    {r.instruction_hi}")
        if r.facility:
            print(f"\n    Nearest suitable: {r.facility.name} ({r.distance_km:.1f} km)")
            print(f"      {r.facility.type}, {r.facility.hours}, {r.facility.phone}")
        for note in r.notes:
            print(f"    note: {note}")
        if r.data_warning:
            print(f"\n    !! {r.data_warning}")

    if state.follow_up:
        print(f"\n  FOLLOW-UP scheduled for {state.follow_up.due_at}")

    for note in state.notes:
        print(f"\n  ! {note}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="what the patient or family said")
    parser.add_argument("--patient", default="self", help="patient's relation to the speaker")
    parser.add_argument("--age", type=int, default=None)
    parser.add_argument("--pregnant", action="store_true")
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--language", default="hi_latn", choices=["en", "hi", "hi_latn"])
    parser.add_argument(
        "--answers",
        nargs="*",
        default=[],
        metavar="concept=answer",
        help="pre-supplied answers, e.g. breathlessness=haan",
    )
    parser.add_argument("--interactive", action="store_true", help="prompt for answers")
    parser.add_argument("--no-llm", action="store_true", help="force the deterministic path")
    args = parser.parse_args()

    record = PatientRecord(
        record_id="cli-session",
        patient_id="cli",
        source_dataset="cli",
        free_text=args.text,
        age_years=args.age,
        pregnant=True if args.pregnant else None,
        narrator_relation=args.patient,
    )

    client = None
    if not args.no_llm:
        candidate = OllamaClient()
        if candidate.available():
            client = candidate
            print("Ollama: available")
        else:
            print("Ollama: NOT available — deterministic fallbacks will run")
    else:
        print("Ollama: disabled by --no-llm")

    answers = AnswerSource(
        answers=dict(pair.split("=", 1) for pair in args.answers if "=" in pair),
        ask=(lambda q, lang: input(f"\n  {q.text(args.language)}\n  > "))
        if args.interactive
        else None,
    )

    # StubPredictor: Phase 4 trained no real model, so the colour here comes from
    # a deterministic fake. The RULES and the agent layer are real.
    graph = SessionGraph(
        predictor=StubPredictor(seed=42),
        calibration=Calibration(
            temperature=1.0, grey_threshold=0.45, target_red_sensitivity=0.95, n_fitted=0
        ),
        client=client,
        audit=AuditLog(),
    )

    state = graph.run(record, answers=answers, lat=args.lat, lon=args.lon)

    if state.stopped_for_safeguarding:
        show_safeguarding(state)
    else:
        show_result(state, args.language)

    print(f"\n{BAR}")
    print(
        f"  session {state.session_id} | {len(graph.audit.steps)} audit steps -> logs/audit.jsonl"
    )
    print("  NOTE: the screening model is a STUB (Phase 4 trained no real model).")
    print("        Danger-sign rules, assertion gating and the agent layer are real.")
    print("        All clinical content is DRAFT, pending clinician sign-off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
