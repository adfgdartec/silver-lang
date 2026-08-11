"""End-to-end Silver compiler pipeline orchestration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from silverlang.bytecode.model import (
    BytecodeProgram,
    assemble,
    disassemble,
    encode_bytecode,
)
from silverlang.frontend.ast import Program
from silverlang.frontend.lexer import Lexer, Token
from silverlang.frontend.parser import Parser
from silverlang.ir.compiler import IRProgram, lower_program
from silverlang.optimizer.passes import OptimizationReport, optimize_program
from silverlang.vm.runtime import VMResult, run_bytecode


@dataclass(frozen=True, slots=True)
class PipelineArtifacts:
    """All visible artifacts generated from one Silver source string."""

    source_digest: str
    tokens: tuple[Token, ...]
    ast: Program
    ir: IRProgram
    optimized_ir: IRProgram
    optimization: OptimizationReport
    bytecode: BytecodeProgram
    disassembly: str
    result: VMResult | None = None

    def manifest(self) -> dict[str, object]:
        bytecode_bytes = encode_bytecode(self.bytecode)
        ir_instructions = sum(
            len(function.instructions) for function in self.ir.functions
        )
        bytecode_instructions = sum(
            len(function.instructions) for function in self.bytecode.functions
        )
        return {
            "schema": "silver.pipeline/diamond-1",
            "source_digest": self.source_digest,
            "token_count": len(self.tokens),
            "function_count": len(self.bytecode.functions),
            "agent_count": len(self.bytecode.agents),
            "model_count": len(self.bytecode.models),
            "ir_instruction_count": ir_instructions,
            "bytecode_instruction_count": bytecode_instructions,
            "optimization": self.optimization.to_dict(),
            "bytecode_sha256": hashlib.sha256(bytecode_bytes).hexdigest(),
            "result": self.result.value if self.result else None,
            "trace_digest": self.result.trace.digest() if self.result else None,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest": self.manifest(),
            "tokens": [token.to_dict() for token in self.tokens],
            "ir": self.ir.to_dict(),
            "optimized_ir": self.optimized_ir.to_dict(),
            "bytecode": self.bytecode.to_dict(),
            "disassembly": self.disassembly,
            "trace": self.result.trace.to_dict() if self.result else None,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def visualize(self, kind: str = "pipeline") -> str:
        from silverlang.visualization.svg import pipeline_svg, trace_svg

        if kind == "pipeline":
            return pipeline_svg(self)
        if kind == "trace":
            if self.result is None:
                raise ValueError("trace visualization requires execute=True")
            return trace_svg(self.result.trace)
        raise ValueError(f"unknown pipeline visualization: {kind}")


def build_pipeline(source: str, *, execute: bool = True) -> PipelineArtifacts:
    tokens = Lexer(source).lex()
    ast = Parser(tokens).parse()
    ir = lower_program(ast)
    optimized_ir, optimization = optimize_program(ir)
    bytecode = assemble(optimized_ir)
    result = run_bytecode(bytecode) if execute else None
    return PipelineArtifacts(
        hashlib.sha256(source.encode("utf-8")).hexdigest(),
        tokens,
        ast,
        ir,
        optimized_ir,
        optimization,
        bytecode,
        disassemble(bytecode),
        result,
    )
