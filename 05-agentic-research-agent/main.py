from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import ResearchAgent
from tools.tools import build_toolbox, Notepad

app = FastAPI(
    title="Agentic AI Research Agent",
    description="A ReAct-style multi-tool research agent (offline-safe).",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_toolbox = build_toolbox(Notepad())


class RunRequest(BaseModel):
    goal: str = Field(..., min_length=1, description="The research goal / question for the agent.")


class ToolInfo(BaseModel):
    name: str
    description: str


class StepModel(BaseModel):
    thought: str
    action: str | None = None
    action_input: str | None = None
    observation: str | None = None


class RunResponse(BaseModel):
    goal: str
    steps: list[StepModel]
    final_answer: str


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/tools", response_model=list[ToolInfo])
def list_tools():
    return [ToolInfo(name=t.name, description=t.description) for t in _toolbox.values()]


@app.post("/api/run", response_model=RunResponse)
def run_agent(req: RunRequest):
    goal = req.goal.strip()
    if not goal:
        raise HTTPException(status_code=422, detail="goal must not be empty")
    agent = ResearchAgent()
    result = agent.run(goal)
    return RunResponse(
        goal=result.goal,
        steps=[
            StepModel(
                thought=s.thought, action=s.action,
                action_input=s.action_input, observation=s.observation,
            )
            for s in result.steps
        ],
        final_answer=result.final_answer or "",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
