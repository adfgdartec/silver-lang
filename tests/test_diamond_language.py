from silverlang.frontend.lexer import Lexer
from silverlang.frontend.parser import parse_source
from silverlang.ir.compiler import lower_program
from silverlang.optimizer.passes import optimize_program
from silverlang.pipeline import build_pipeline
from silverlang.vm.runtime import run_source


SOURCE = """
agent researcher:
    goal "summarize a protein signal"
    tool "memory.lookup"

model tiny_gpt:
    vocab 128
    hidden 16
    layers 2

fn main():
    x = 2 + 3 * 4
    return x
"""


def test_lexer_emits_indentation_and_keywords():
    tokens = Lexer(SOURCE).lex()
    kinds = [token.kind for token in tokens]

    assert "AGENT" in kinds
    assert "MODEL" in kinds
    assert "FN" in kinds
    assert "INDENT" in kinds
    assert "DEDENT" in kinds


def test_parser_and_ir_keep_agents_models_and_functions_visible():
    ast = parse_source(SOURCE)
    ir = lower_program(ast)

    assert len(ir.agents) == 1
    assert len(ir.models) == 1
    assert ir.functions[0].name == "main"
    assert ir.to_dict()["schema"] == "silver.ir/diamond-1"


def test_vm_runs_expression_and_records_trace():
    result = run_source(SOURCE)

    assert result.value == 14
    assert result.trace.digest()
    assert result.trace.events[0].name == "enter"


def test_optimizer_folds_constants_without_hiding_report():
    ir = lower_program(parse_source(SOURCE))
    optimized, report = optimize_program(ir)

    assert report.changed
    assert report.before_instructions > report.after_instructions
    assert optimized.functions[0].instructions[0].op == "CONST"
    assert optimized.functions[0].instructions[0].args == (14,)


def test_full_pipeline_contains_every_visible_stage():
    artifacts = build_pipeline(SOURCE)
    manifest = artifacts.manifest()

    assert manifest["schema"] == "silver.pipeline/diamond-1"
    assert manifest["result"] == 14
    assert manifest["trace_digest"]
    assert manifest["bytecode_sha256"]
    assert artifacts.optimization.changed
    assert "0000 CONST 14" in artifacts.disassembly
    assert artifacts.bytecode.to_dict()["schema"] == "silver.bytecode/diamond-1"
    assert artifacts.visualize("pipeline").startswith("<svg")
    assert artifacts.visualize("trace").startswith("<svg")
