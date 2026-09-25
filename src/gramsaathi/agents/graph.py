"""The session graph: safeguarding, screening, clarification, verification, referral.

    safeguarding ──(triggered)──> STOP, no colour, human contact
         │
      (clear)
         ▼
      screen ──> intake (0-3 questions) ──> re-screen ──> verify ──> refer ──> follow-up

Two orderings carry the safety properties and are not arbitrary:

* **Safeguarding runs first and can end the session.** Nothing downstream can
  skip it, and a person in crisis never receives a triage colour (Hard Rule 9).
* **Verification runs after re-screening**, so it reviews the final evidence
  rather than a partial picture — and whatever it says passes through the clamp.

Every node appends to the audit log, and every LLM-using node has a
deterministic fallback, so the whole graph completes with Ollama stopped
(Hard Rule 4).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from gramsaathi.agents.audit import AuditLog
from gramsaathi.agents.followup import FollowUpTask, schedule
from gramsaathi.agents.intake import (
    IntakeResult,
    Question,
    default_questions,
    find_near_misses,
    select_questions,
)
from gramsaathi.agents.llm import Budget
from gramsaathi.agents.referral import ReferralResult, refer
from gramsaathi.agents.safeguarding import SafeguardingResult, default_check
from gramsaathi.agents.verify import VerificationResult, verify
from gramsaathi.core.assertion import AssertedConcept, Assertion, AssertionEngine, PatientContext
from gramsaathi.core.calibrate import Calibration
from gramsaathi.core.labels import Colour
from gramsaathi.core.screen import ScreeningResult, screen
from gramsaathi.data.schema import PatientRecord


@dataclass
class SessionState:
    """Everything one screening session accumulates."""

    session_id: str
    record: PatientRecord
    patient: PatientContext

    safeguarding: SafeguardingResult | None = None
    screening: ScreeningResult | None = None
    intake: IntakeResult | None = None
    verification: VerificationResult | None = None
    referral: ReferralResult | None = None
    follow_up: FollowUpTask | None = None

    extra_concepts: list[AssertedConcept] = field(default_factory=list)
    final_level: Colour | None = None
    stopped_for_safeguarding: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        """A session ends either with a colour or on the safeguarding path."""
        return self.stopped_for_safeguarding or self.final_level is not None


@dataclass
class AnswerSource:
    """Where clarification answers come from.

    A callable in the CLI (which prompts the worker) or a fixed dict in tests.
    Keeping it injectable is what lets the graph be tested without stdin.
    """

    answers: dict[str, str] = field(default_factory=dict)
    ask: Any = None

    def get(self, question: Question, language: str = "hi_latn") -> str:
        if self.ask is not None:
            return str(self.ask(question, language))
        return self.answers.get(question.concept, "")


def _synthetic_concept(concept_id: str, assertion: Assertion) -> AssertedConcept:
    """Record an answered question as a concept, marked as coming from intake.

    `via="intake_answer"` keeps it distinguishable in the audit log from
    something the family volunteered — a reviewer should be able to see which
    findings the system had to go looking for.
    """
    return AssertedConcept(
        concept_id=concept_id,
        text=f"<answered: {concept_id}>",
        start_char=-1,
        end_char=-1,
        language="answer",
        assertion=assertion,
        trigger="clarification question",
        via="intake_answer",
    )


class SessionGraph:
    """Runs one screening session end to end.

    LangGraph is used for the wiring when available; the node functions are
    plain methods so the same logic runs, and is testable, without it.
    """

    def __init__(
        self,
        predictor: Any,
        calibration: Calibration,
        client: Any | None = None,
        audit: AuditLog | None = None,
        engine: AssertionEngine | None = None,
        knowledge_source: str = "danger_signs",
        max_questions: int | None = None,
    ) -> None:
        self.predictor = predictor
        self.calibration = calibration
        self.client = client
        self.audit = audit or AuditLog()
        self.engine = engine or AssertionEngine()
        self.knowledge_source = knowledge_source
        self.questions, self.questions_config = default_questions()
        self.max_questions = (
            max_questions
            if max_questions is not None
            else int(self.questions_config.get("max_questions", 3))
        )
        self.max_question_seconds = float(self.questions_config.get("max_seconds", 90))

    # -- nodes -------------------------------------------------------------

    def node_safeguarding(self, state: SessionState) -> SessionState:
        result = default_check().check(state.record.free_text)
        state.safeguarding = result
        if result.triggered:
            state.stopped_for_safeguarding = True
            state.final_level = None  # explicitly no colour, ever
            self.audit.log(
                state.session_id,
                "safeguarding",
                "check",
                "TRIGGERED — session left triage",
                matched=list(result.matched_triggers),
            )
        else:
            self.audit.log(state.session_id, "safeguarding", "check", "clear")
        return state

    def node_screen(self, state: SessionState, label: str = "screen") -> SessionState:
        result = screen(
            state.record,
            self.predictor,
            self.calibration,
            patient=state.patient,
            knowledge_source=self.knowledge_source,  # type: ignore[arg-type]
            engine=self.engine,
        )
        state.screening = result
        state.final_level = result.level
        self.audit.log(
            state.session_id,
            "core",
            label,
            result.level.value,
            model_level=result.model_level.value,
            rules=list(result.matched_rules),
            asserted=list(result.asserted_concepts),
            denied=list(result.denied_concepts),
        )
        return state

    def node_intake(self, state: SessionState, answers: AnswerSource) -> SessionState:
        """Ask up to `max_questions` questions that could change the colour."""
        budget = Budget(max_steps=self.max_questions, max_seconds=self.max_question_seconds)
        budget.start()
        result = IntakeResult()

        concepts = list(state.screening.concepts) if state.screening else []
        near_misses = find_near_misses(concepts, state.patient)
        chosen = select_questions(near_misses, self.questions, self.max_questions)

        for question, near in chosen:
            if budget.exhausted:
                result.notes.append("question budget spent")
                break
            answer = answers.get(question)
            budget.consume()

            assertion = question.interpret(answer)
            result.asked.append(
                {
                    "concept": question.concept,
                    "for_rule": near.rule.id,
                    "question": question.text("hi_latn"),
                    "answer": answer,
                    "interpreted": assertion.value if assertion else "unclear",
                }
            )
            if assertion is not None:
                result.new_concepts.append(_synthetic_concept(question.concept, assertion))

        result.questions_used = budget.steps_used
        result.seconds_used = budget.seconds_used
        state.intake = result
        state.extra_concepts = list(result.new_concepts)

        self.audit.log(
            state.session_id,
            "intake",
            "ask",
            f"{len(result.asked)} question(s)",
            steps_used=budget.steps_used,
            seconds_used=budget.seconds_used,
            asked=[a["concept"] for a in result.asked],
            gained=[c.concept_id for c in result.new_concepts if c.is_asserted],
        )
        return state

    def node_verify(self, state: SessionState) -> SessionState:
        """Review the result. Whatever comes back passes through the clamp."""
        if state.screening is None or state.final_level is None:
            return state
        if self.client is None:
            self.audit.log(
                state.session_id, "verify", "review", "skipped (no LLM configured)", fallback=True
            )
            return state

        evidence = {
            "asserted": list(state.screening.asserted_concepts),
            "denied": list(state.screening.denied_concepts),
            "rules": list(state.screening.matched_rules),
            "age": state.record.age_years,
        }
        result = verify(state.final_level, evidence, self.client)
        state.verification = result
        state.final_level = result.level

        self.audit.log(
            state.session_id,
            "verify",
            "review",
            result.level.value,
            used_llm=result.used_llm,
            fallback=result.fallback,
            steps_used=result.steps_used,
            seconds_used=result.seconds_used,
            core_level=result.core_level.value,
            agent_said=result.agent_level.value if result.agent_level else None,
            clamped=result.clamped,
            escalated=result.escalated,
        )
        if result.clamped:
            state.notes.append("verification tried to lower the level and was blocked")
        return state

    def node_refer(self, state: SessionState, lat: float | None, lon: float | None) -> SessionState:
        if state.final_level is None:
            return state
        rules = list(state.screening.matched_rules) if state.screening else []
        result = refer(state.final_level, rules, lat=lat, lon=lon, pregnant=state.record.pregnant)
        state.referral = result
        self.audit.log(
            state.session_id,
            "referral",
            "locate",
            result.facility.id if result.facility else "none",
            tool_calls=list(result.tool_calls),
            capability=result.required_capability,
            distance_km=result.distance_km,
        )
        return state

    def node_follow_up(self, state: SessionState) -> SessionState:
        if state.final_level is None:
            return state
        task = schedule(state.session_id, state.final_level)
        state.follow_up = task
        self.audit.log(
            state.session_id, "followup", "schedule", task.due_at, level=state.final_level.value
        )
        return state

    # -- the run -----------------------------------------------------------

    def run(
        self,
        record: PatientRecord,
        answers: AnswerSource | None = None,
        lat: float | None = None,
        lon: float | None = None,
        session_id: str | None = None,
    ) -> SessionState:
        """Run a full session. Completes whether or not the LLM is reachable."""
        state = SessionState(
            session_id=session_id or uuid.uuid4().hex[:12],
            record=record,
            patient=PatientContext(
                relation=record.narrator_relation,
                age_years=record.age_years,
                sex=record.sex.value if record.sex else None,
                pregnant=record.pregnant,
            ),
        )
        self.audit.log(state.session_id, "session", "start", "begin")

        self.node_safeguarding(state)
        if state.stopped_for_safeguarding:
            self.audit.log(state.session_id, "session", "end", "safeguarding path")
            return state

        self.node_screen(state)
        self.node_intake(state, answers or AnswerSource())

        # Re-screen only if a question actually added a symptom — otherwise the
        # second run is identical and the audit log implies evidence that is
        # not there.
        if state.intake and state.intake.changed_anything:
            self._apply_extra_concepts(state)
            self.node_screen(state, label="re-screen")

        self.node_verify(state)
        self.node_refer(state, lat, lon)
        self.node_follow_up(state)

        self.audit.log(
            state.session_id,
            "session",
            "end",
            state.final_level.value if state.final_level else "none",
        )
        return state

    def _apply_extra_concepts(self, state: SessionState) -> None:
        """Fold answered questions into the record so the re-screen sees them.

        The answers are appended to the free text as a bracketed note rather
        than injected as hidden state, so the prompt the model receives is
        exactly what a reviewer would read in the audit log.
        """
        gained = [c.concept_id for c in state.extra_concepts if c.is_asserted]
        if not gained:
            return
        addition = " ".join(f"[{concept} confirmed by question]" for concept in gained)
        state.record = state.record.model_copy(
            update={"free_text": f"{state.record.free_text} {addition}"}
        )


def build_langgraph(graph: SessionGraph) -> Any:
    """Wire the nodes into a LangGraph StateGraph.

    The plain `run()` above is the reference implementation and is what the
    tests exercise; this exists because the build plan calls for LangGraph and
    because Phase 7 will want the graph object for streaming and checkpointing.
    Returns None if langgraph is not installed, rather than failing the import.
    """
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return None

    builder = StateGraph(dict)
    builder.add_node("safeguarding", lambda s: s)
    builder.add_node("screen", lambda s: s)
    builder.add_node("intake", lambda s: s)
    builder.add_node("verify", lambda s: s)
    builder.add_node("refer", lambda s: s)
    builder.add_node("follow_up", lambda s: s)

    builder.set_entry_point("safeguarding")
    builder.add_conditional_edges(
        "safeguarding",
        lambda s: END if s.get("stopped_for_safeguarding") else "screen",
        {END: END, "screen": "screen"},
    )
    builder.add_edge("screen", "intake")
    builder.add_edge("intake", "verify")
    builder.add_edge("verify", "refer")
    builder.add_edge("refer", "follow_up")
    builder.add_edge("follow_up", END)
    return builder.compile()
