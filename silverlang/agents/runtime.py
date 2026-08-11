"""Deterministic agent runtime for Silver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from silverlang.core.trace import TraceLog


Tool = Callable[[Mapping[str, object]], object]


@dataclass(frozen=True, slots=True)
class AgentPlanItem:
    """One deterministic planned tool call."""

    index: int
    tool: str
    reason: str
    input: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "tool": self.tool,
            "reason": self.reason,
            "input": dict(self.input),
        }


@dataclass(frozen=True, slots=True)
class AgentStep:
    index: int
    tool: str
    reason: str
    input: Mapping[str, object]
    output: object
    memory_before: Mapping[str, object]
    memory_after: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "tool": self.tool,
            "reason": self.reason,
            "input": dict(self.input),
            "output": self.output,
            "memory_before": dict(self.memory_before),
            "memory_after": dict(self.memory_after),
        }


@dataclass(frozen=True, slots=True)
class AgentRun:
    """Full inspectable result of one agent execution."""

    agent: str
    goal: str
    task: str
    plan: tuple[AgentPlanItem, ...]
    steps: tuple[AgentStep, ...]
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.agent_run/diamond-1",
            "agent": self.agent,
            "goal": self.goal,
            "task": self.task,
            "plan": [item.to_dict() for item in self.plan],
            "steps": [step.to_dict() for step in self.steps],
            "digest": self.digest,
        }

    def explain(self) -> str:
        lines = [
            f"Agent {self.agent} pursued: {self.task}",
            f"Goal: {self.goal}",
            f"Steps: {len(self.steps)}",
            f"Digest: {self.digest}",
        ]
        for step in self.steps:
            lines.append(f"- {step.index}: {step.tool} because {step.reason}")
        return "\n".join(lines)

    def visualize(self) -> str:
        from silverlang.visualization.svg import agent_run_svg

        return agent_run_svg(self.to_dict())


@dataclass(slots=True)
class Agent:
    name: str
    goal: str
    tools: dict[str, Tool]
    memory: dict[str, object] = field(default_factory=dict)
    trace: TraceLog = field(default_factory=TraceLog)
    steps: list[AgentStep] = field(default_factory=list)

    def run(self, task: str, *, max_steps: int = 4) -> dict[str, object]:
        return self.execute(task, max_steps=max_steps).to_dict()

    def execute(self, task: str, *, max_steps: int = 4) -> AgentRun:
        self.trace.append("agent", "start", agent=self.name, goal=self.goal, task=task)
        plan = self._plan(task, max_steps)
        for item in plan:
            before = dict(self.memory)
            output = self.tools[item.tool](item.input)
            self.memory[f"step_{item.index}"] = output
            step = AgentStep(
                len(self.steps),
                item.tool,
                item.reason,
                item.input,
                output,
                before,
                dict(self.memory),
            )
            self.steps.append(step)
            self.trace.append("agent", "tool", **step.to_dict())
        run = AgentRun(
            self.name, self.goal, task, plan, tuple(self.steps), self.trace.digest()
        )
        self.trace.append("agent", "finish", result=run.to_dict())
        return run

    def replay_matches(self, task: str, *, max_steps: int = 4) -> bool:
        left = Agent(self.name, self.goal, dict(self.tools), dict(self.memory))
        right = Agent(self.name, self.goal, dict(self.tools), dict(self.memory))
        return (
            left.execute(task, max_steps=max_steps).digest
            == right.execute(task, max_steps=max_steps).digest
        )

    def _plan(self, task: str, max_steps: int) -> tuple[AgentPlanItem, ...]:
        names = sorted(self.tools)
        if not names:
            return ()
        return tuple(
            AgentPlanItem(
                index,
                names[index % len(names)],
                "round-robin deterministic tool selection",
                {"task": task, "step": index, "goal": self.goal},
            )
            for index in range(max_steps)
        )
