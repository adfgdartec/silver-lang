import json

from silverlang.bytecode.model import (
    assemble,
    decode_bytecode,
    disassemble,
    encode_bytecode,
)
from silverlang.frontend.parser import parse_source
from silverlang.ir.compiler import lower_program
from silverlang.optimizer.passes import optimize_program
from silverlang.tools.cli import main
from silverlang.vm.runtime import run_bytecode


SOURCE = """
fn main():
    value = (10 - 3) * 2
    return value
"""


def _bytecode():
    optimized, _ = optimize_program(lower_program(parse_source(SOURCE)))
    return assemble(optimized)


def test_bytecode_round_trips_and_executes():
    bytecode = _bytecode()
    encoded = encode_bytecode(bytecode)
    decoded = decode_bytecode(encoded)

    assert decoded.to_dict() == bytecode.to_dict()
    assert run_bytecode(decoded).value == 14
    assert "RETURN" in disassemble(decoded)


def test_cli_pipeline_outputs_json(capsys, tmp_path):
    source = tmp_path / "program.sv"
    source.write_text(SOURCE, encoding="utf-8")

    assert main(["pipeline", str(source)]) == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)

    assert payload["manifest"]["result"] == 14
    assert payload["bytecode"]["schema"] == "silver.bytecode/diamond-1"


def test_cli_bytecode_can_write_artifact(tmp_path):
    source = tmp_path / "program.sv"
    target = tmp_path / "program.sbc"
    source.write_text(SOURCE, encoding="utf-8")

    assert main(["bytecode", str(source), "-o", str(target)]) == 0
    assert run_bytecode(decode_bytecode(target.read_bytes())).value == 14


def test_cli_visualize_writes_svg(tmp_path):
    source = tmp_path / "program.sv"
    target = tmp_path / "pipeline.svg"
    source.write_text(SOURCE, encoding="utf-8")

    assert main(["visualize", str(source), "-o", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("<svg")


def test_cli_accepts_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(SOURCE))
    assert main(["run", "-"]) == 0
    assert capsys.readouterr().out.strip() == "14"


def test_trace_can_be_queried():
    artifacts = __import__("silverlang").build_pipeline(SOURCE)
    assert artifacts.result.trace.counts()["vm"] > 0
    assert artifacts.result.trace.by_kind("vm")
