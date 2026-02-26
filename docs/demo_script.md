# Demo Video Script (<= 4 minutes)

## Goal
Show end-to-end execution, conditional routing differences, and state updates.

## Pre-demo checks (10-15s)
-  terminal at project root.
- Confirm `.env`, `credentials.json`, `calendar_token.json`, and `gmail_token.json` are present.
- logs show node-by-node updates and execution trace.

## Scenario 1: High-confidence request with travel check (1.5-2 min)

Command:

```bash
python main.py --thread-id demo-1 --request "Schedule an in-person project sync at Hamra, Beirut next Tuesday at 2pm for 1 hour with ali@example.com and noha@example.com, then email them the confirmation"
```


- `triage` produces structured object (intent, confidence, extracted fields).
- Conditional route goes through `travel` before execution.
- `travel` agent uses commute + weather tools to assess feasibility.
- `calendar` and `email` nodes are both executed.
- Final output confirms both actions.
- Execution trace shows state progression across nodes.

## Scenario 2: Ambiguous request (Critic branch) (1-1.5 min)

Command:

```bash
python main.py --thread-id demo-2 --request "Arrange something with the team next week and message everyone"
```

- `triage` confidence is lower and/or clarification flag is true.
- Conditional edge routes to `critic`.
- If critic rejects plan, flow goes to `final` without tool execution.
- Final response explains issue/needed clarification.

## Scenario 3: Memory/checkpoint demonstration (45-60s)

Commands:

```bash
python main.py --thread-id demo-3 --request "Schedule a design review tomorrow at 11am with sara@example.com"
python main.py --thread-id demo-3 --request "Now email sara and confirm that meeting"
```


- Same `thread_id` reused.
- Graph uses `MemorySaver` checkpointer.
- This satisfies stateful execution and checkpointing requirement.

