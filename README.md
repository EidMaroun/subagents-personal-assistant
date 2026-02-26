# COE749 - Multi-Agent LangGraph Personal Assistant

This project is a non-trivial personal assistant that coordinates scheduling and communication tasks through a LangGraph workflow.

## What this demonstrates

- Multi-agent architecture with distinct roles:
  - `Triage Agent` (structured parsing + routing signals)
  - `Critic Agent` (validation gate for low-confidence plans)
  - `Travel Agent` (commute + weather feasibility for in-person meetings)
  - `Calendar Agent` (Google Calendar tools)
  - `Email Agent` (Gmail tool)
- Different toolsets by agent:
  - Travel agent: `estimate_travel_time`, `check_weather_risk`
  - Calendar agent: `get_available_time_slots`, `create_calendar_event`
  - Email agent: `send_email`
- Pydantic graph state with mixed field types and `Optional` fields.
- In-memory checkpointing via `MemorySaver`.
- Structured Output Mode (SOM) with Pydantic schema in triage (and critic).
- Conditional edges that change execution path.

## Project structure

- `agents/personal_assistant_graph.py`: state model, agent roles, nodes, edges, conditional routing, graph compile.
- `tools/calendar_tool.py`: Google Calendar tools.
- `tools/email_tool.py`: Gmail send tool.
- `tools/travel_tool.py`: travel-time and weather feasibility tools.
- `main.py`: CLI runner with clean step-by-step streaming output plus streamed agent messages.
- `ui_app.py`: local Tkinter frontend with live timeline and streamed agent output.
- `docs/demo_script.md`: ready-to-record demo flow (<=4 min).
- `docs/report_outline.md`: report template aligned with assignment rubric.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables in `.env`:

```env
OPENAI_API_KEY=your_key
MODEL_NAME=gpt-4.1
```

4. Ensure Google API files exist in repo root:
- `credentials.json`
- `calendar_token.json` (generated on first calendar auth)
- `gmail_token.json` (generated on first Gmail auth)

## Run

Run a single request:

```bash
python main.py --request "Schedule a team sync next Tuesday at 2pm for 1 hour with ali@example.com then email the team"
```

Use same thread to show checkpointed memory across turns:

```bash
python main.py --thread-id demo-123 --request "Schedule a design review tomorrow at 11am with sara@example.com"
python main.py --thread-id demo-123 --request "Now email sara and confirm the meeting details"
```

Run a local visual timeline frontend:

```bash
python ui_app.py
```

## Conditional edge behavior

Core routing decisions:

- `triage -> critic` when confidence is low or clarification is needed.
- `triage -> work_gateway` otherwise.
- `work_gateway -> travel/calendar/email/final` based on parsed intent.
- `travel -> critic` when travel is not feasible; otherwise continue execution.
- `calendar -> email` when both actions are needed.
- `critic -> final` when plan is rejected.

## Notes

- Timezone default is `Asia/Beirut` unless user explicitly specifies another timezone.
- The execution trace in state (`execution_trace`) is printed to provide evidence of meaningful state updates.
- This repo intentionally uses your existing Google Calendar/Gmail integrations.
