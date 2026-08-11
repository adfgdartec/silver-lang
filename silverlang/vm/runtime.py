"""Deterministic Silver VM for the executable subset."""

from __future__ import annotations

from dataclasses import dataclass, field

from silverlang.bytecode.model import BytecodeFunction, BytecodeProgram, assemble
from silverlang.core.errors import SilverError
from silverlang.core.trace import TraceLog
from silverlang.frontend.parser import parse_source
from silverlang.ir.compiler import IRFunction, IRProgram, lower_program
from silverlang.optimizer.passes import optimize_program


@dataclass(slots=True)
class VMResult:
    value: object
    trace: TraceLog
    globals: dict[str, object] = field(default_factory=dict)


class SilverVM:
    """Small stack VM with deterministic trace events."""

    def __init__(self, program: IRProgram | BytecodeProgram):
        self.program = program
        self.functions = {function.name: function for function in program.functions}
        self.trace = TraceLog()

    def call(self, name: str = "main") -> VMResult:
        if name not in self.functions:
            raise SilverError("VM_FUNCTION", f"unknown function {name!r}")
        env: dict[str, object] = {}
        value = self._execute(self.functions[name], env)
        return VMResult(value, self.trace, env)

    def _execute(
        self, function: IRFunction | BytecodeFunction, env: dict[str, object]
    ) -> object:
        stack: list[object] = []
        self.trace.append("vm", "enter", function=function.name)
        for pc, instruction in enumerate(function.instructions):
            op = instruction.op if hasattr(instruction, "op") else instruction.name
            self.trace.append("vm", op, pc=pc, args=instruction.args, stack=list(stack))
            if op == "CONST":
                stack.append(instruction.args[0])
            elif op == "LOAD":
                stack.append(env[instruction.args[0]])
            elif op == "STORE":
                env[instruction.args[0]] = stack.pop()
            elif op in {"ADD", "SUB", "MUL", "DIV"}:
                right = stack.pop()
                left = stack.pop()
                stack.append(_binary(op, left, right))
            elif op == "RETURN":
                value = stack.pop() if stack else None
                self.trace.append("vm", "return", function=function.name, value=value)
                return value
            else:
                raise SilverError("VM_OPCODE", f"unknown opcode {op}")
        return None


def _binary(op: str, left: object, right: object) -> object:
    if op == "ADD":
        return left + right
    if op == "SUB":
        return left - right
    if op == "MUL":
        return left * right
    if op == "DIV":
        return left / right
    raise AssertionError(op)


def run_source(source: str) -> VMResult:
    ir = lower_program(parse_source(source))
    optimized, _ = optimize_program(ir)
    return SilverVM(assemble(optimized)).call("main")


def run_bytecode(program: BytecodeProgram) -> VMResult:
    return SilverVM(program).call("main")
