"""Lower Silver AST into a compact explicit IR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from silverlang.frontend.ast import (
    AgentDef,
    Assign,
    Binary,
    FunctionDef,
    Literal,
    ModelDef,
    Name,
    Program,
    Return,
)


@dataclass(frozen=True, slots=True)
class IRInstruction:
    op: str
    args: tuple[object, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"op": self.op, "args": self.args}


@dataclass(frozen=True, slots=True)
class IRFunction:
    name: str
    instructions: tuple[IRInstruction, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "instructions": [item.to_dict() for item in self.instructions],
        }


@dataclass(frozen=True, slots=True)
class IRProgram:
    functions: tuple[IRFunction, ...]
    agents: tuple[dict[str, object], ...]
    models: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.ir/diamond-1",
            "functions": [item.to_dict() for item in self.functions],
            "agents": self.agents,
            "models": self.models,
        }


def lower_program(program: Program) -> IRProgram:
    functions = []
    agents = []
    models = []
    for item in program.items:
        if isinstance(item, FunctionDef):
            functions.append(_lower_function(item))
        elif isinstance(item, AgentDef):
            agents.append(asdict(item))
        elif isinstance(item, ModelDef):
            models.append(asdict(item))
    return IRProgram(tuple(functions), tuple(agents), tuple(models))


def _lower_function(function: FunctionDef) -> IRFunction:
    instructions: list[IRInstruction] = []
    for statement in function.body:
        if isinstance(statement, Assign):
            _lower_expr(statement.expr, instructions)
            instructions.append(IRInstruction("STORE", (statement.name,)))
        elif isinstance(statement, Return):
            _lower_expr(statement.expr, instructions)
            instructions.append(IRInstruction("RETURN"))
    return IRFunction(function.name, tuple(instructions))


def _lower_expr(expr: object, instructions: list[IRInstruction]) -> None:
    if isinstance(expr, Literal):
        instructions.append(IRInstruction("CONST", (expr.value,)))
    elif isinstance(expr, Name):
        instructions.append(IRInstruction("LOAD", (expr.value,)))
    elif isinstance(expr, Binary):
        _lower_expr(expr.left, instructions)
        _lower_expr(expr.right, instructions)
        mapping = {"+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV"}
        instructions.append(IRInstruction(mapping[expr.operator]))
    else:
        raise TypeError(f"unsupported expression: {type(expr).__name__}")
