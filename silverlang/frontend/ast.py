"""Silver AST nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Program:
    items: Sequence[object]


@dataclass(frozen=True, slots=True)
class FunctionDef:
    name: str
    body: Sequence[object]


@dataclass(frozen=True, slots=True)
class AgentDef:
    name: str
    goal: str
    tools: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelDef:
    name: str
    vocab: int = 256
    hidden: int = 32
    layers: int = 2
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Assign:
    name: str
    expr: object


@dataclass(frozen=True, slots=True)
class Return:
    expr: object


@dataclass(frozen=True, slots=True)
class Binary:
    left: object
    operator: str
    right: object


@dataclass(frozen=True, slots=True)
class Literal:
    value: object


@dataclass(frozen=True, slots=True)
class Name:
    value: str
