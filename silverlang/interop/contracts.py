"""Interop contracts for Python, C++, and Java Silver agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class AgentContract:
    language: str
    name: str
    tools: tuple[str, ...]
    trace_schema: str = "silver.trace/diamond-1"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.agent_contract/diamond-1",
            "language": self.language,
            "name": self.name,
            "tools": self.tools,
            "trace_schema": self.trace_schema,
            "metadata": dict(self.metadata),
        }


def python_agent(name: str, tools: tuple[str, ...]) -> AgentContract:
    return AgentContract("python", name, tools)


def cpp_agent(name: str, tools: tuple[str, ...]) -> AgentContract:
    return AgentContract("cpp", name, tools, metadata={"abi": "silver_agent_v1"})


def java_agent(name: str, tools: tuple[str, ...]) -> AgentContract:
    return AgentContract(
        "java", name, tools, metadata={"interface": "dev.silver.Agent"}
    )
