"""Silver bytecode model and text/binary-safe encoding."""

from __future__ import annotations

import json
from dataclasses import dataclass

from silverlang.ir.compiler import IRProgram


OPCODES = {
    "CONST": 1,
    "LOAD": 2,
    "STORE": 3,
    "ADD": 10,
    "SUB": 11,
    "MUL": 12,
    "DIV": 13,
    "RETURN": 20,
}
NAMES = {value: key for key, value in OPCODES.items()}


@dataclass(frozen=True, slots=True)
class BytecodeInstruction:
    opcode: int
    name: str
    args: tuple[object, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"opcode": self.opcode, "name": self.name, "args": self.args}


@dataclass(frozen=True, slots=True)
class BytecodeFunction:
    name: str
    instructions: tuple[BytecodeInstruction, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "instructions": [
                instruction.to_dict() for instruction in self.instructions
            ],
        }


@dataclass(frozen=True, slots=True)
class BytecodeProgram:
    functions: tuple[BytecodeFunction, ...]
    agents: tuple[dict[str, object], ...] = ()
    models: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.bytecode/diamond-1",
            "functions": [function.to_dict() for function in self.functions],
            "agents": self.agents,
            "models": self.models,
        }


def assemble(program: IRProgram) -> BytecodeProgram:
    functions = []
    for function in program.functions:
        instructions = []
        for instruction in function.instructions:
            if instruction.op not in OPCODES:
                raise ValueError(f"unsupported IR opcode: {instruction.op}")
            instructions.append(
                BytecodeInstruction(
                    OPCODES[instruction.op], instruction.op, instruction.args
                )
            )
        functions.append(BytecodeFunction(function.name, tuple(instructions)))
    return BytecodeProgram(tuple(functions), program.agents, program.models)


def disassemble(program: BytecodeProgram) -> str:
    lines = ["; silver bytecode diamond-1"]
    for function in program.functions:
        lines.append(f"fn {function.name}:")
        for index, instruction in enumerate(function.instructions):
            args = " ".join(json.dumps(arg, sort_keys=True) for arg in instruction.args)
            suffix = f" {args}" if args else ""
            lines.append(f"  {index:04d} {instruction.name}{suffix}")
    return "\n".join(lines) + "\n"


def encode_bytecode(program: BytecodeProgram) -> bytes:
    payload = json.dumps(program.to_dict(), sort_keys=True, separators=(",", ":"))
    return payload.encode("utf-8")


def decode_bytecode(data: bytes | str) -> BytecodeProgram:
    payload = json.loads(data.decode("utf-8") if isinstance(data, bytes) else data)
    functions = []
    for raw_function in payload["functions"]:
        instructions = []
        for raw_instruction in raw_function["instructions"]:
            name = raw_instruction["name"]
            opcode = int(raw_instruction["opcode"])
            if OPCODES.get(name) != opcode:
                raise ValueError(f"invalid opcode mapping for {name}: {opcode}")
            instructions.append(
                BytecodeInstruction(
                    opcode, name, tuple(raw_instruction.get("args", ()))
                )
            )
        functions.append(BytecodeFunction(raw_function["name"], tuple(instructions)))
    return BytecodeProgram(
        tuple(functions),
        tuple(payload.get("agents", ())),
        tuple(payload.get("models", ())),
    )
