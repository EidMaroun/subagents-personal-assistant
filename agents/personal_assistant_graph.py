from __future__ import annotations

import os
import warnings
from datetime import datetime, timedelta
from typing import Any, Dict, Generator, List, Literal, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tools.calendar_tool import create_calendar_event, get_available_time_slots
from tools.email_tool import send_email
from tools.travel_tool import check_weather_risk, estimate_travel_time


class TriageDecision(BaseModel):
    """Structured parse of the user request."""

    intent: Literal["calendar", "email", "calendar_and_email", "general"]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_clarification: bool = False

    title: Optional[str] = None
    details: Optional[str] = None
    timezone: str = "Asia/Beirut"

    start_time_iso: Optional[str] = None
    end_time_iso: Optional[str] = None
    attendees: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    travel_origin: Optional[str] = None

    email_to: List[str] = Field(default_factory=list)
    email_cc: List[str] = Field(default_factory=list)
    email_subject: Optional[str] = None
    email_body: Optional[str] = None

    assumptions: List[str] = Field(default_factory=list)


class CriticDecision(BaseModel):
    """Critic result used for conditional routing."""

    approve: bool
    reason: str
    revision_hint: Optional[str] = None


class TravelDecision(BaseModel):
    feasible: bool
    risk_level: Literal["low", "medium", "high"]
    reason: str
    recommendation: Optional[str] = None


class AssistantState(BaseModel):
    """Graph state with mixed field types and optional values."""

    thread_id: str = Field(default_factory=lambda: str(uuid4()))
    user_request: str

    triage: Optional[TriageDecision] = None
    critic: Optional[CriticDecision] = None
    travel_decision: Optional[TravelDecision] = None

    calendar_result: Optional[str] = None
    email_result: Optional[str] = None
    travel_result: Optional[str] = None
    final_response: Optional[str] = None

    requires_calendar: bool = False
    requires_email: bool = False
    requires_travel_check: bool = False
    travel_feasible: Optional[bool] = None
    executed_nodes: List[str] = Field(default_factory=list)
    execution_trace: List[Dict[str, Any]] = Field(default_factory=list)
    node_streams: Dict[str, List[str]] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)


load_dotenv()
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1")
model = init_chat_model(MODEL_NAME)

# LangChain structured-output internals can emit noisy serializer warnings for parsed payloads.
warnings.filterwarnings(
    "ignore",
    message=r".*Pydantic serializer warnings:.*",
    category=UserWarning,
)

triage_model = model.with_structured_output(TriageDecision)
critic_model = model.with_structured_output(CriticDecision)
travel_decision_model = model.with_structured_output(TravelDecision)

CALENDAR_AGENT_PROMPT = (
    "You are a calendar scheduling assistant. "
    "Parse natural language scheduling requests (e.g., 'next Tuesday at 2pm') "
    "into proper ISO datetime formats. "
    "Schedule the event in my local timezone: Asia/Beirut. "
    "Use get_available_time_slots to check availability when needed. "
    "Use create_calendar_event to schedule events. "
    "Always confirm what was scheduled in your final response."
)

calendar_agent = create_agent(
    model,
    tools=[create_calendar_event, get_available_time_slots],
    system_prompt=CALENDAR_AGENT_PROMPT,
)

email_agent = create_agent(
    model,
    tools=[send_email],
    system_prompt=(
        "You are the Email Agent. Use send_email when the request requires sending an email. "
        "Use concise professional tone and include a clear subject and body if missing by inferring from context. "
        "Never claim an email was sent unless tool output confirms it."
    ),
)

travel_agent = create_agent(
    model,
    tools=[estimate_travel_time, check_weather_risk],
    system_prompt=(
        "You are the Travel Logistics Agent. "
        "For in-person meetings, estimate commute time and weather risk near meeting time. "
        "Use tools and summarize whether travel seems feasible with buffers."
    ),
)

TRIAGE_PROMPT = """
You are the Triage Agent for a personal assistant workflow.

Parse the user request into the schema.
Rules:
- intent must be one of: calendar, email, calendar_and_email, general.
- confidence should reflect how certain you are about extracted fields.
- needs_clarification=true if critical fields are missing.
- Convert relative date/time expressions into ISO local datetime without offset.
- timezone defaults to Asia/Beirut unless explicitly provided.
- If request asks to schedule AND notify someone by email, choose calendar_and_email.
""".strip()

CRITIC_PROMPT = """
You are the Critic Agent.
Given the triage decision and user request, decide if the plan is safe and executable.
Reject (approve=false) if key fields are missing or confidence is too low.
Keep reason short and actionable.
""".strip()

TRAVEL_DECISION_PROMPT = """
You are a travel feasibility evaluator.
Given the meeting details and travel tool outputs, decide if scheduling is feasible.
Mark feasible=false when risk is high or travel constraints are severe.
""".strip()


def _append_trace(state: AssistantState, node: str, note: str) -> Dict[str, Any]:
    snapshot = {
        "node": node,
        "note": note,
        "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        "has_triage": state.triage is not None,
        "requires_calendar": state.requires_calendar,
        "requires_email": state.requires_email,
        "has_calendar_result": state.calendar_result is not None,
        "has_email_result": state.email_result is not None,
        "error_count": len(state.errors),
    }
    return {
        "executed_nodes": [*state.executed_nodes, node],
        "execution_trace": [*state.execution_trace, snapshot],
    }


def _extract_final_text(agent_result: Dict[str, Any]) -> str:
    messages = agent_result.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                joined = " ".join(
                    chunk.get("text", "")
                    for chunk in content
                    if isinstance(chunk, dict) and chunk.get("type") == "text"
                ).strip()
                if joined:
                    return joined
    return "No assistant summary returned."


def _message_to_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        joined = " ".join(
            chunk.get("text", "")
            for chunk in content
            if isinstance(chunk, dict) and chunk.get("type") == "text"
        ).strip()
        return joined
    return ""


def _run_agent_stream(agent: Any, user_text: str) -> tuple[str, List[str]]:
    captured: List[str] = []
    last_ai_text = "No assistant summary returned."

    for step in agent.stream({"messages": [{"role": "user", "content": user_text}]}):
        for update in step.values():
            for message in update.get("messages", []):
                text = _message_to_text(message)
                if not text:
                    continue
                msg_type = getattr(message, "type", "message")
                captured.append(f"{msg_type}: {text}")
                if msg_type == "ai":
                    last_ai_text = text

    return last_ai_text, captured


def triage_node(state: AssistantState) -> Dict[str, Any]:
    beirut_now = datetime.now(ZoneInfo("Asia/Beirut"))
    result = triage_model.invoke(
        [
            {"role": "system", "content": TRIAGE_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current datetime in Asia/Beirut: {beirut_now.isoformat(timespec='seconds')}\n"
                    f"User request: {state.user_request}\n"
                    "Resolve relative dates like 'next Tuesday' against the current datetime above."
                ),
            },
        ]
    )
    updates = {
        "triage": result.model_dump(),
        "requires_calendar": result.intent in {"calendar", "calendar_and_email"},
        "requires_email": result.intent in {"email", "calendar_and_email"} and bool(result.email_to),
        "requires_travel_check": bool(result.location),
    }
    if result.intent in {"email", "calendar_and_email"} and not result.email_to:
        updates["errors"] = [*state.errors, "Email action requested but recipients are missing; skipping email step."]
    updates.update(_append_trace(state, "triage", f"intent={result.intent}, confidence={result.confidence:.2f}"))
    return updates


def critic_node(state: AssistantState) -> Dict[str, Any]:
    triage_payload = state.triage.model_dump() if state.triage else {}
    result = critic_model.invoke(
        [
            {"role": "system", "content": CRITIC_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User request: {state.user_request}\n"
                    f"Triage decision: {triage_payload}"
                ),
            },
        ]
    )
    updates = {"critic": result.model_dump()}
    if (
        not result.approve
        and state.requires_calendar
        and state.requires_email
        and state.triage
        and _can_execute_calendar(state.triage)
    ):
        updates["requires_email"] = False
        updates["errors"] = [*state.errors, f"Email step skipped by critic: {result.reason}"]
    updates.update(_append_trace(state, "critic", f"approve={result.approve}; reason={result.reason}"))
    return updates


def calendar_node(state: AssistantState) -> Dict[str, Any]:
    if not state.triage:
        err = "Calendar node reached without triage decision."
        return {
            "errors": [*state.errors, err],
            **_append_trace(state, "calendar", "skipped due to missing triage"),
        }

    t = state.triage
    title = t.title or "Untitled meeting"

    start_iso = t.start_time_iso
    end_iso = t.end_time_iso
    if start_iso and not end_iso:
        parsed = datetime.fromisoformat(start_iso)
        end_iso = (parsed + timedelta(hours=1)).isoformat(timespec="seconds")

    if not start_iso or not end_iso:
        note = "Calendar step skipped: missing start or end time."
        return {
            "calendar_result": note,
            "errors": [*state.errors, note],
            **_append_trace(state, "calendar", "skipped due to missing datetime fields"),
        }

    # Hard guard against overlaps: check busy blocks before any create call.
    availability_text = get_available_time_slots.invoke(
        {
            "start_time": start_iso,
            "end_time": end_iso,
            "timezone": t.timezone,
            "calendar_ids": ["primary"],
        }
    )
    if _has_calendar_conflict(availability_text):
        note = (
            f"Requested slot is busy. Event not created.\n"
            f"Requested: {start_iso} to {end_iso} ({t.timezone})\n"
            f"{availability_text}"
        )
        return {
            "calendar_result": note,
            "errors": [*state.errors, "Calendar conflict detected; skipped event creation."],
            "node_streams": {**state.node_streams, "calendar": [availability_text, note]},
            "calendar_stream": [availability_text, note],
            **_append_trace(state, "calendar", "conflict found; creation skipped"),
        }

    request_text = (
        f"Schedule this event using tools if needed.\n"
        f"title={title}\n"
        f"start_time={start_iso}\n"
        f"end_time={end_iso}\n"
        f"timezone={t.timezone}\n"
        f"attendees={t.attendees}\n"
        f"location={t.location or ''}\n"
        f"details={t.details or ''}\n"
        f"availability_precheck={availability_text}\n"
        "The slot is available based on precheck. Proceed to create_calendar_event."
    )

    final_text, stream_lines = _run_agent_stream(calendar_agent, request_text)
    node_streams = {**state.node_streams, "calendar": stream_lines}

    updates = {"calendar_result": final_text, "node_streams": node_streams, "calendar_stream": stream_lines}
    updates.update(_append_trace(state, "calendar", "calendar toolchain executed"))
    return updates


def travel_node(state: AssistantState) -> Dict[str, Any]:
    if not state.triage:
        err = "Travel node reached without triage decision."
        return {
            "errors": [*state.errors, err],
            **_append_trace(state, "travel", "skipped due to missing triage"),
        }

    t = state.triage
    if not t.location or not t.start_time_iso:
        note = "Travel check skipped: missing location or start_time."
        return {
            "travel_result": note,
            "travel_feasible": True,
            "node_streams": {**state.node_streams, "travel": [note]},
            "travel_stream": [note],
            **_append_trace(state, "travel", "skipped due to incomplete travel context"),
        }

    origin = t.travel_origin or "Beirut, Lebanon"
    request_text = (
        "Assess travel feasibility for this meeting using tools.\n"
        f"origin={origin}\n"
        f"destination={t.location}\n"
        f"event_time={t.start_time_iso}\n"
        "Consider commute practicality and weather."
    )

    final_text, stream_lines = _run_agent_stream(travel_agent, request_text)
    decision = travel_decision_model.invoke(
        [
            {"role": "system", "content": TRAVEL_DECISION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Meeting request: {state.user_request}\n"
                    f"Travel assessment text: {final_text}\n"
                    f"Tool output lines: {stream_lines}"
                ),
            },
        ]
    )

    node_streams = {**state.node_streams, "travel": stream_lines}
    updates = {
        "travel_result": final_text,
        "travel_feasible": decision.feasible,
        "travel_decision": decision.model_dump(),
        "node_streams": node_streams,
        "travel_stream": stream_lines,
    }
    updates.update(
        _append_trace(
            state,
            "travel",
            f"travel feasibility={decision.feasible}, risk={decision.risk_level}",
        )
    )
    return updates


def email_node(state: AssistantState) -> Dict[str, Any]:
    if not state.triage:
        err = "Email node reached without triage decision."
        return {
            "errors": [*state.errors, err],
            **_append_trace(state, "email", "skipped due to missing triage"),
        }

    t = state.triage
    if not t.email_to:
        note = "Email step skipped: no recipients provided."
        return {
            "email_result": note,
            "errors": [*state.errors, note],
            "node_streams": {**state.node_streams, "email": [note]},
            "email_stream": [note],
            **_append_trace(state, "email", "skipped due to missing recipients"),
        }

    subject = t.email_subject or (f"Update: {t.title}" if t.title else "Update")
    body = t.email_body or (
        f"Hello,\n\n"
        f"Here is an update regarding: {t.title or 'your request'}.\n"
        f"{state.calendar_result or t.details or ''}\n\n"
        f"Best regards"
    )

    request_text = (
        "Send an email using the tool with the following fields:\n"
        f"to={t.email_to}\n"
        f"cc={t.email_cc}\n"
        f"subject={subject}\n"
        f"body={body}"
    )

    final_text, stream_lines = _run_agent_stream(email_agent, request_text)
    node_streams = {**state.node_streams, "email": stream_lines}

    updates = {"email_result": final_text, "node_streams": node_streams, "email_stream": stream_lines}
    updates.update(_append_trace(state, "email", "email toolchain executed"))
    return updates


def final_node(state: AssistantState) -> Dict[str, Any]:
    if state.critic and not state.critic.approve and not state.calendar_result and not state.email_result:
        summary = (
            "Execution blocked by critic.\n"
            f"Reason: {state.critic.reason}\n"
            f"Revision hint: {state.critic.revision_hint or 'Provide missing details and retry.'}"
        )
    else:
        chunks = ["Personal assistant workflow completed."]
        if state.travel_result:
            chunks.append(f"Travel: {state.travel_result}")
        if state.calendar_result:
            chunks.append(f"Calendar: {state.calendar_result}")
        if state.email_result:
            chunks.append(f"Email: {state.email_result}")
        if state.errors:
            chunks.append("Notes: " + " | ".join(state.errors))
        if state.triage and state.triage.assumptions:
            chunks.append("Assumptions: " + "; ".join(state.triage.assumptions))
        summary = "\n".join(chunks)

    updates = {"final_response": summary}
    updates.update(_append_trace(state, "final", "response compiled"))
    return updates


def triage_router(state: AssistantState) -> str:
    if not state.triage:
        return "critic"
    if state.triage.needs_clarification or state.triage.confidence < 0.72:
        return "critic"
    return "work"


def critic_router(state: AssistantState) -> str:
    if state.critic and not state.critic.approve:
        if state.travel_feasible is False:
            return "final"
        if state.requires_calendar and state.triage and _can_execute_calendar(state.triage):
            return "work"
        return "final"
    return "work"


def work_router(state: AssistantState) -> str:
    if state.requires_calendar and state.requires_travel_check:
        return "travel"
    if state.requires_calendar:
        return "calendar"
    if state.requires_email:
        return "email"
    return "final"


def post_calendar_router(state: AssistantState) -> str:
    if state.requires_email:
        return "email"
    return "final"


def post_travel_router(state: AssistantState) -> str:
    if state.travel_feasible is False:
        return "critic"
    if state.requires_calendar:
        return "calendar"
    if state.requires_email:
        return "email"
    return "final"


def work_gateway(state: AssistantState) -> Dict[str, Any]:
    return _append_trace(state, "work_gateway", "routing to execution agent")


def _can_execute_calendar(triage: TriageDecision) -> bool:
    return bool(triage.start_time_iso and (triage.end_time_iso or triage.start_time_iso) and triage.timezone)


def _has_calendar_conflict(availability_text: str) -> bool:
    text = (availability_text or "").strip().lower()
    if not text:
        return False
    if "fully available" in text:
        return False
    if "busy time slots" in text:
        return True
    if "calendar api error" in text or "failed to fetch availability" in text:
        # Fail-safe: don't create events when availability cannot be verified.
        return True
    return False


def build_graph():
    graph = StateGraph(AssistantState)

    graph.add_node("triage", triage_node)
    graph.add_node("critic", critic_node)
    graph.add_node("work_gateway", work_gateway)
    graph.add_node("travel", travel_node)
    graph.add_node("calendar", calendar_node)
    graph.add_node("email", email_node)
    graph.add_node("final", final_node)

    graph.add_edge(START, "triage")
    graph.add_conditional_edges(
        "triage",
        triage_router,
        {
            "critic": "critic",
            "work": "work_gateway",
        },
    )

    graph.add_conditional_edges(
        "work_gateway",
        work_router,
        {
            "travel": "travel",
            "calendar": "calendar",
            "email": "email",
            "final": "final",
        },
    )

    graph.add_conditional_edges(
        "travel",
        post_travel_router,
        {
            "critic": "critic",
            "calendar": "calendar",
            "email": "email",
            "final": "final",
        },
    )

    graph.add_conditional_edges(
        "critic",
        critic_router,
        {
            "work": "work_gateway",
            "final": "final",
        },
    )

    graph.add_conditional_edges(
        "calendar",
        post_calendar_router,
        {
            "email": "email",
            "final": "final",
        },
    )

    graph.add_edge("email", "final")
    graph.add_edge("final", END)

    return graph.compile(checkpointer=MemorySaver())


def run_request(user_request: str, thread_id: Optional[str] = None, debug: bool = True) -> AssistantState:
    app = build_graph()
    state = AssistantState(user_request=user_request, thread_id=thread_id or str(uuid4()))
    config = {"configurable": {"thread_id": state.thread_id}}

    for event in app.stream(state.model_dump(), config=config):
        if debug:
            for node_name, payload in event.items():
                print(f"[{node_name}] update -> {payload}")

    snapshot_values = app.get_state(config).values
    if isinstance(snapshot_values, AssistantState):
        return snapshot_values
    return AssistantState.model_validate(snapshot_values)


def stream_request(user_request: str, thread_id: Optional[str] = None) -> Generator[Dict[str, Any], None, AssistantState]:
    app = build_graph()
    state = AssistantState(user_request=user_request, thread_id=thread_id or str(uuid4()))
    config = {"configurable": {"thread_id": state.thread_id}}

    for event in app.stream(state.model_dump(), config=config):
        snapshot_values = app.get_state(config).values
        current_state = snapshot_values if isinstance(snapshot_values, AssistantState) else AssistantState.model_validate(snapshot_values)
        for node_name, payload in event.items():
            yield {
                "type": "node",
                "thread_id": state.thread_id,
                "node": node_name,
                "payload": payload,
                "state": current_state,
            }

    snapshot_values = app.get_state(config).values
    final_state = snapshot_values if isinstance(snapshot_values, AssistantState) else AssistantState.model_validate(snapshot_values)
    yield {
        "type": "final",
        "thread_id": state.thread_id,
        "state": final_state,
    }
    return final_state


if __name__ == "__main__":
    sample_query = (
        "Schedule a project sync next Tuesday at 2pm for 1 hour with ali@example.com "
        "then email the team that the meeting is confirmed."
    )
    result = run_request(sample_query, debug=True)
    print("\nFINAL RESPONSE:\n")
    print(result.final_response)
