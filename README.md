# 🔎 Agentic AI — Autonomous Multi-Tool Research Agent

> A ReAct-style (**Thought → Action → Observation**) autonomous research agent built with FastAPI, executing compound goals over a modular toolset with zero mandatory external API dependencies.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Architecture](https://img.shields.io/badge/Architecture-ReAct%20Loop-orange?style=flat)](#architecture--execution-flow)
[![CI](https://github.com/HarshithGhanashyam/05-agentic-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshithGhanashyam/05-agentic-research-agent/actions)

---

## Architecture & Execution Flow

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as FastAPI Endpoint (/api/run)
    participant Planner as ReAct Planner Engine
    participant Tools as Tool Registry

    Client->>API: POST /api/run { "goal": "Who is Ada Lovelace and calculate 12*(7+3)" }
    API->>Planner: Initialize ReAct Execution Loop
    loop Step Execution (Thought → Action → Observation)
        Planner->>Planner: Decompose Compound Goal into Subgoals
        Planner->>Tools: Dispatch Tool (e.g. calculator / wikipedia / search)
        Tools-->>Planner: Return Observation & Output State
    end
    Planner-->>API: Synthesized Response + Execution Trace
    API-->>Client: HTTP 200 OK (Trace History + Final Answer)
```

---

## Key Features

- **Compound-Goal Decomposition**: Automatically splits complex prompts (e.g. `"Who is Ada Lovelace and calculate 12*(7+3)"`) into logical subgoals solved sequentially.
- **Offline-Safe Reasoning**: Core decision brain uses a transparent, deterministic goal-decomposition planner (`agent.plan_next_action`). Runs offline without network dependencies or API keys.
- **Pluggable LLM Adapter**: Swapping in an LLM (e.g. Claude / OpenAI) requires changing a single function call in `plan_next_action`.
- **Graceful Degradation**: Outbound network tools (`web_search`, `wikipedia_summary`, `fetch_url`) degrade cleanly to `UNAVAILABLE` observations without throwing uncaught runtime exceptions.
- **AST-Based Safe Evaluation**: Calculator tool relies strictly on Python's `ast` parsing — zero unsafe `eval()` executions.
- **Full Trace Transparency**: Returns explicit ReAct execution step arrays (thought / action / action_input / observation) alongside the final synthesized answer.

---

## API Reference

| Endpoint | Method | Description |
|---|:---:|---|
| `/api/health` | `GET` | Service liveness check |
| `/api/tools` | `GET` | List all registered agent tools |
| `/api/run` | `POST` | Dispatch goal payload `{"goal": "..."}` |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000` to interact with the web interface, or call via CLI:

```bash
curl -X POST http://localhost:8000/api/run \
  -H "Content-Type: application/json" \
  -d '{"goal": "Who is Alan Turing and calculate sqrt(144)"}'
```

---

## Project Structure

```
.
├── main.py           # FastAPI application & REST routing
├── agent.py          # ReAct reasoning loop & planner engine
├── tools/
│   └── tools.py      # Calculator, Wikipedia, web search, URL fetch, notepad
└── static/
    └── index.html    # Browser user interface
```
