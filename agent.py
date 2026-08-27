"""
Rule-based ReAct-style agent.

Real LLM-driven ReAct agents let a language model choose the next
Thought -> Action -> Observation step. This agent reproduces the same
control loop and trace format, but the "brain" choosing actions is a
transparent, deterministic goal-decomposition planner instead of an
LLM call — so it runs fully offline and its behavior is fully
inspectable/testable. Swapping the planner for an LLM call is a
one-function change (see `plan_next_action`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from tools.tools import Notepad, Tool, build_toolbox

MAX_STEPS = 6


@dataclass
class Step:
    thought: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None


@dataclass
class AgentRun:
    goal: str
    steps: List[Step] = field(default_factory=list)
    final_answer: Optional[str] = None


CALC_PATTERN = re.compile(
    r"(calculate|compute|what is|what's)\s+"
    r"([0-9(].*|(?:sqrt|sin|cos|tan|log|log10|exp|abs|round)\(.*)", re.I
)
WHO_IS_PATTERN = re.compile(r"who\s+is\s+([a-z0-9 .'-]+?)(?:\?|,|and|$)", re.I)
WHAT_IS_PATTERN = re.compile(r"what\s+is\s+(?:a |an |the )?([a-z0-9 .'-]+?)(?:\?|,|and|$)", re.I)
URL_PATTERN = re.compile(r"https?://\S+")


def _split_subgoals(goal: str) -> List[str]:
    """Split a compound goal like 'who is X and calculate Y' into parts."""
    parts = re.split(r"\band\b|;|\n", goal, flags=re.I)
    return [p.strip() for p in parts if p.strip()]


def plan_next_action(goal: str, remaining_subgoals: List[str], scratch: List[Step]) -> Step:
    """
    Decide the next Thought/Action given the current subgoal queue.
    This is the piece you'd replace with `client.messages.create(...)`
    to turn this into a true LLM-driven ReAct agent.
    """
    if not remaining_subgoals:
        return Step(thought="All subgoals resolved. Ready to synthesize final answer.")

    sub = remaining_subgoals[0]

    url_match = URL_PATTERN.search(sub)
    if url_match:
        return Step(
            thought=f"This subgoal references a URL — I should fetch it directly.",
            action="fetch_url",
            action_input=url_match.group(0),
        )

    calc_match = CALC_PATTERN.search(sub)
    if calc_match:
        expr = calc_match.group(2).strip()
        return Step(
            thought=f"This subgoal asks for a calculation. I'll use the calculator tool on '{expr}'.",
            action="calculator",
            action_input=expr,
        )

    who_match = WHO_IS_PATTERN.search(sub)
    if who_match:
        topic = who_match.group(1).strip()
        return Step(
            thought=f"This subgoal asks about a person/entity ('{topic}'). "
                     f"I'll check Wikipedia first for a reliable summary.",
            action="wikipedia_summary",
            action_input=topic,
        )

    what_match = WHAT_IS_PATTERN.search(sub)
    if what_match:
        topic = what_match.group(1).strip()
        return Step(
            thought=f"This subgoal asks for a definition/fact about '{topic}'. "
                     f"I'll check Wikipedia for a summary.",
            action="wikipedia_summary",
            action_input=topic,
        )

    # Fallback: treat the whole subgoal as a web search query
    return Step(
        thought=f"No specific pattern matched subgoal '{sub}'. Falling back to a general web search.",
        action="web_search",
        action_input=sub,
    )


class ResearchAgent:
    def __init__(self) -> None:
        self.notepad = Notepad()
        self.toolbox = build_toolbox(self.notepad)

    def run(self, goal: str) -> AgentRun:
        run = AgentRun(goal=goal)
        subgoals = _split_subgoals(goal)
        resolved_facts: List[str] = []

        step_count = 0
        while subgoals and step_count < MAX_STEPS:
            step = plan_next_action(goal, subgoals, run.steps)
            step_count += 1

            if step.action is None:
                run.steps.append(step)
                break

            tool: Optional[Tool] = self.toolbox.get(step.action)
            if tool is None:
                step.observation = f"ERROR: unknown tool '{step.action}'"
            else:
                step.observation = tool.func(step.action_input or "")
                resolved_facts.append(f"[{step.action}('{step.action_input}')] -> {step.observation}")

            run.steps.append(step)
            subgoals.pop(0)  # this subgoal is resolved (successfully or with a graceful failure)

        run.final_answer = self._synthesize(goal, resolved_facts)
        return run

    @staticmethod
    def _synthesize(goal: str, facts: List[str]) -> str:
        if not facts:
            return "I wasn't able to take any actions for this goal."
        lines = [f"Based on {len(facts)} tool call(s), here's what I found for: \"{goal}\"", ""]
        for i, f in enumerate(facts, 1):
            lines.append(f"{i}. {f}")
        lines.append("")
        lines.append("(Sources are cited inline above by tool name; UNAVAILABLE entries indicate "
                      "this sandbox has no outbound network access, but the reasoning steps that "
                      "produced them are still valid.)")
        return "\n".join(lines)
