# 🔎 Agentic AI — Autonomous Multi-Tool Research Agent

A ReAct-style (**Thought → Action → Observation**) research agent built with FastAPI,
exposing a small toolset (calculator, Wikipedia lookup, web search, URL fetch, notepad)
that it chains together to answer compound questions.

## Why it's fully offline-safe
The "brain" that decides which tool to call next is a transparent, deterministic
goal-decomposition planner (`agent.plan_next_action`) rather than a hard dependency on
an external LLM API. That means:
- It runs and is fully testable with **zero network access or API keys**.
- Every decision is inspectable — no black-box prompting.
- Swapping in a real LLM (e.g. Claude) to choose actions is a one-function change:
  replace `plan_next_action` with a call to `client.messages.create(...)` that asks
  the model to pick the next tool given the trace so far.

Network-dependent tools (`web_search`, `wikipedia_summary`, `fetch_url`) degrade
gracefully to an `UNAVAILABLE: ...` observation instead of crashing when there's no
outbound internet — the agent still completes its reasoning loop and reports what it
*would* have looked up.

## Features
- Compound-goal decomposition: `"Who is Ada Lovelace and calculate 12*(7+3)"` is split
  into subgoals and solved with the right tool per subgoal.
- Safe AST-based calculator (no `eval`).
- Full ReAct trace returned to the client (thought / action / action_input / observation
  per step) plus a synthesized final answer.
- Minimal dependency-free HTML/JS frontend served at `/`.

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Open `http://localhost:8000` in a browser, or hit the API directly:

```bash
curl -X POST http://localhost:8000/api/run \
  -H "Content-Type: application/json" \
  -d '{"goal": "Who is Alan Turing and calculate sqrt(144)"}'
```

## API
| Endpoint          | Method | Description                         |
|-------------------|--------|--------------------------------------|
| `/api/health`     | GET    | Liveness check                      |
| `/api/tools`      | GET    | List available tools                |
| `/api/run`        | POST   | Run the agent on a goal `{"goal": "..."}` |

## Project layout
```
main.py           FastAPI app + routes
agent.py          ReAct loop + rule-based planner
tools/tools.py    Tool implementations (calculator, wikipedia, search, fetch, notepad)
static/index.html Minimal browser UI
```

## Tests performed
- `/api/health`, `/api/tools`, `/api/run` (single-tool and multi-tool compound goals),
  index page (HTTP 200), and 422 validation on an empty goal — all verified live against
  a running uvicorn server with `curl`.
