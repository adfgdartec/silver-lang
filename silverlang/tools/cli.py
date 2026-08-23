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
from silverlang import __version__
from silverlang.ecosystem import (
    ecosystem_doctor,
    history_health,
    initialize_project,
    run_experiment,
    stored_runs,
    validate_experiment_report,
    compare_experiment_reports,
)
from silverlang.reporting import render_experiment_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="silver")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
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
    doctor_command = sub.add_parser("doctor", help="inspect the installed Silver ecosystem")
    doctor_command.add_argument("--compact", action="store_true")
    init_command = sub.add_parser("init", help="create a runnable Silver ML project")
    init_command.add_argument("directory")
    init_command.add_argument("--name", default="silver-demo")
    init_command.add_argument("--force", action="store_true")
    experiment_command = sub.add_parser(
        "experiment", help="run data-to-model training from a Silver project config"
    )
    experiment_command.add_argument("config")
    experiment_command.add_argument("-o", "--output")
    health_command = sub.add_parser("health", help="analyze a JSON metric history")
    health_command.add_argument("history")
    runs_command = sub.add_parser("runs", help="list durable local Silver runs")
    runs_command.add_argument("directory")
    report_command = sub.add_parser("report", help="render a standalone visual experiment report")
    report_command.add_argument("experiment_report")
    report_command.add_argument("-o", "--output")
    decisions_command = sub.add_parser("decisions", help="show ranked debugging decisions from an experiment report")
    decisions_command.add_argument("experiment_report")
    validate_command = sub.add_parser("validate", help="validate a report and its visual artifacts")
    validate_command.add_argument("experiment_report")
    validate_command.add_argument("--strict", action="store_true")
    compare_command = sub.add_parser("compare", help="compare a candidate report with a baseline")
    compare_command.add_argument("baseline")
    compare_command.add_argument("candidate")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        indent = None if args.compact else 2
        print(json.dumps(ecosystem_doctor().to_dict(), indent=indent, sort_keys=True))
        return 0
    if args.command == "init":
        created = initialize_project(
            args.directory, name=args.name, force=args.force
        )
        print(json.dumps({key: str(path) for key, path in created.items()}, indent=2))
        return 0
    if args.command == "experiment":
        print(json.dumps(
            run_experiment(args.config, output=args.output).to_dict(),
            indent=2,
            sort_keys=True,
        ))
        return 0
    if args.command == "health":
        print(json.dumps(history_health(args.history), indent=2, sort_keys=True))
        return 0
    if args.command == "runs":
        print(json.dumps(stored_runs(args.directory), indent=2, sort_keys=True))
        return 0
    if args.command == "report":
        path = render_experiment_dashboard(args.experiment_report, output=args.output)
        print(json.dumps({"report": str(path)}, indent=2))
        return 0
    if args.command == "decisions":
        report = json.loads(Path(args.experiment_report).read_text(encoding="utf-8"))
        print(json.dumps(report.get("decision_plan", {}), indent=2, sort_keys=True))
        return 0
    if args.command == "validate":
        result = validate_experiment_report(args.experiment_report, strict=args.strict)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    if args.command == "compare":
        print(json.dumps(compare_experiment_reports(args.baseline, args.candidate), indent=2, sort_keys=True))
        return 0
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
