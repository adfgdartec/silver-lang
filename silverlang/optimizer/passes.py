"""Deterministic IR optimizer passes for Silver."""

from __future__ import annotations

from dataclasses import dataclass

from silverlang.ir.compiler import IRFunction, IRInstruction, IRProgram


@dataclass(frozen=True, slots=True)
class OptimizationReport:
    """Summary of optimizer changes."""

    before_instructions: int
    after_instructions: int
    passes: tuple[str, ...]
    changes: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.optimizer/diamond-1",
            "before_instructions": self.before_instructions,
            "after_instructions": self.after_instructions,
            "passes": self.passes,
            "changes": self.changes,
            "changed": self.changed,
        }


def optimize_program(program: IRProgram) -> tuple[IRProgram, OptimizationReport]:
    """Run safe deterministic optimizer passes.

    The current optimizer performs constant folding and removes dead
    instructions that occur after a return. It does not alter agents or model
    declarations because those are review metadata as well as executable
    pipeline inputs.
    """

    before = _instruction_count(program)
    changes: list[str] = []
    functions = []
    for function in program.functions:
        folded, fold_changes = _constant_fold(function)
        cleaned, clean_changes = _remove_after_return(folded)
        functions.append(cleaned)
        changes.extend(
            f"{function.name}: {item}" for item in (*fold_changes, *clean_changes)
        )
    optimized = IRProgram(tuple(functions), program.agents, program.models)
    after = _instruction_count(optimized)
    return optimized, OptimizationReport(
        before,
        after,
        ("constant_folding", "dead_after_return"),
        tuple(changes),
    )


def _constant_fold(function: IRFunction) -> tuple[IRFunction, tuple[str, ...]]:
    stack: list[object] = []
    output: list[IRInstruction] = []
    changes: list[str] = []
    for instruction in function.instructions:
        if instruction.op == "CONST":
            stack.append(instruction.args[0])
            output.append(instruction)
            continue
        if instruction.op in {"ADD", "SUB", "MUL", "DIV"} and _top_two_constants(
            output
        ):
            right = stack.pop()
            left = stack.pop()
            folded = _fold(instruction.op, left, right)
            output.pop()
            output.pop()
            output.append(IRInstruction("CONST", (folded,)))
            stack.append(folded)
            changes.append(f"folded {instruction.op} into CONST {folded!r}")
            continue
        if instruction.op in {"LOAD", "STORE", "RETURN"}:
            stack.clear()
        output.append(instruction)
    return IRFunction(function.name, tuple(output)), tuple(changes)


def _remove_after_return(function: IRFunction) -> tuple[IRFunction, tuple[str, ...]]:
    output = []
    removed = 0
    done = False
    for instruction in function.instructions:
        if done:
            removed += 1
            continue
        output.append(instruction)
        if instruction.op == "RETURN":
            done = True
    changes = (f"removed {removed} instruction(s) after RETURN",) if removed else ()
    return IRFunction(function.name, tuple(output)), changes


def _top_two_constants(instructions: list[IRInstruction]) -> bool:
    return (
        len(instructions) >= 2
        and instructions[-1].op == "CONST"
        and instructions[-2].op == "CONST"
    )


def _fold(op: str, left: object, right: object) -> object:
    if op == "ADD":
        return left + right
    if op == "SUB":
        return left - right
    if op == "MUL":
        return left * right
    if op == "DIV":
        return left / right
    raise AssertionError(op)


def _instruction_count(program: IRProgram) -> int:
    return sum(len(function.instructions) for function in program.functions)
