"""Silver command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from silverlang.bytecode.model import assemble, encode_bytecode
from silverlang.frontend.lexer import Lexer, Token
from silverlang.frontend.parser import Parser
from silverlang.frontend.ast import Program
from silverlang.ir.compiler import IRProgram, lower_program
from silverlang.optimizer.passes import OptimizationReport, optimize_program
from silverlang.pipeline import build_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="silver")
    sub = parser.add_subparsers(dest="command", required=True)
    commands = (
        "lex",
        "parse",
        "ir",
        "optimize",
        "bytecode",
        "disasm",
        "run",
        "trace",
        "pipeline",
        "visualize",
    )
    for name in commands:
        command = sub.add_parser(name)
        command.add_argument("file")
        if name in {"bytecode", "pipeline", "visualize"}:
            command.add_argument("-o", "--output")
        if name == "visualize":
            command.add_argument(
                "--kind",
                choices=("pipeline", "trace"),
                default="pipeline",
            )
    args = parser.parse_args(argv)
    source = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    if args.command == "lex":
        print(json.dumps([token.to_dict() for token in _tokens(source)], indent=2))
    elif args.command == "parse":
        print(_ast(source))
    elif args.command == "ir":
        print(json.dumps(_ir(source).to_dict(), indent=2))
    elif args.command == "optimize":
        optimized, report = _optimized(source)
        print(
            json.dumps(
                {
                    "report": report.to_dict(),
                    "ir": optimized.to_dict(),
                },
                indent=2,
            )
        )
    elif args.command == "bytecode":
        optimized, _ = _optimized(source)
        bytecode = assemble(optimized)
        payload = encode_bytecode(bytecode)
        if args.output:
            Path(args.output).write_bytes(payload)
        else:
            print(payload.decode("utf-8"))
    elif args.command == "disasm":
        artifacts = build_pipeline(source, execute=False)
        print(artifacts.disassembly, end="")
    elif args.command == "run":
        artifacts = build_pipeline(source)
        print(artifacts.result.value)
    elif args.command == "trace":
        artifacts = build_pipeline(source)
        print(json.dumps(artifacts.result.trace.to_dict(), indent=2))
    elif args.command == "pipeline":
        artifacts = build_pipeline(source)
        payload = artifacts.to_json()
        if args.output:
            Path(args.output).write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    elif args.command == "visualize":
        artifacts = build_pipeline(source)
        svg = artifacts.visualize(args.kind)
        if args.output:
            Path(args.output).write_text(svg + "\n", encoding="utf-8")
        else:
            print(svg)
    return 0


def _tokens(source: str) -> tuple[Token, ...]:
    return Lexer(source).lex()


def _ast(source: str) -> Program:
    return Parser(_tokens(source)).parse()


def _ir(source: str) -> IRProgram:
    return lower_program(_ast(source))


def _optimized(source: str) -> tuple[IRProgram, OptimizationReport]:
    return optimize_program(_ir(source))


if __name__ == "__main__":
    raise SystemExit(main())
