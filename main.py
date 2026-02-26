import argparse
from textwrap import shorten
from uuid import uuid4

from agents.personal_assistant_graph import AssistantState, stream_request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LangGraph personal assistant")
    parser.add_argument("--request", type=str, required=True, help="Natural language request for the assistant")
    parser.add_argument("--thread-id", type=str, default=None, help="Optional thread id for checkpointed memory")
    return parser.parse_args()


def _line(char: str = "-", width: int = 72) -> str:
    return char * width


def _summarize(node: str, state: AssistantState, payload: dict | None = None) -> str:
    payload = payload or {}
    if node == "triage" and state.triage:
        return (
            f"intent={state.triage.intent} | confidence={state.triage.confidence:.2f} | "
            f"calendar={state.requires_calendar} | email={state.requires_email}"
        )
    if node == "triage" and payload.get("triage"):
        triage = payload["triage"]
        return (
            f"intent={triage.get('intent')} | confidence={float(triage.get('confidence', 0.0)):.2f} | "
            f"calendar={payload.get('requires_calendar')} | email={payload.get('requires_email')}"
        )
    if node == "critic" and state.critic:
        status = "approved" if state.critic.approve else "rejected"
        return f"critic={status} | {shorten(state.critic.reason, width=90, placeholder='...')}"
    if node == "calendar":
        return shorten(state.calendar_result or "calendar step finished", width=100, placeholder="...")
    if node == "travel":
        status = "unknown" if state.travel_feasible is None else ("feasible" if state.travel_feasible else "not feasible")
        return f"travel={status} | {shorten(state.travel_result or 'travel step finished', width=88, placeholder='...')}"
    if node == "email":
        return shorten(state.email_result or "email step finished", width=100, placeholder="...")
    if node == "work_gateway":
        return "routing to execution agent"
    if node == "final":
        return "aggregating final response"
    return "step completed"


def _print_node_stream(payload: dict) -> None:
    lines = []
    if "calendar_stream" in payload:
        lines = payload.get("calendar_stream", [])
    elif "travel_stream" in payload:
        lines = payload.get("travel_stream", [])
    elif "email_stream" in payload:
        lines = payload.get("email_stream", [])

    for line in lines:
        print(f"  -> {shorten(line, width=120, placeholder='...')}")


def _print_trace(state: AssistantState) -> None:
    print("\n" + _line("="))
    print("Execution Trace")
    print(_line("="))
    for idx, item in enumerate(state.execution_trace, start=1):
        print(f"{idx:02d}. {item['timestamp']} | {item['node']:<12} | {item['note']}")


def main() -> None:
    args = parse_args()
    thread_id = args.thread_id or str(uuid4())

    print(_line("="))
    print("LangGraph Personal Assistant")
    print(_line("="))
    print(f"Thread ID: {thread_id}")
    print(f"Request: {args.request}")
    print(_line())

    final_state: AssistantState | None = None
    for event in stream_request(user_request=args.request, thread_id=thread_id):
        if event["type"] == "node":
            node = event["node"]
            state = event["state"]
            payload = event.get("payload", {})
            summary = _summarize(node, state, payload)
            print(f"[{node.upper():<12}] {summary}")
            _print_node_stream(payload)
        elif event["type"] == "final":
            final_state = event["state"]

    if not final_state:
        raise RuntimeError("No final state received from graph stream")

    print("\n" + _line("="))
    print("Final Response")
    print(_line("="))
    print(final_state.final_response)

    if final_state.errors:
        print("\n" + _line("="))
        print("Notes")
        print(_line("="))
        for err in final_state.errors:
            print(f"- {err}")

    _print_trace(final_state)


if __name__ == "__main__":
    main()
