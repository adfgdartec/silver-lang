"""Silver's public Python surface.

Use the low-level compiler pieces when you want the machinery. Use the workbench
helpers when you want the whole thing in one hand: source in, trace and visuals
out.
"""

from silverlang.core.trace import TraceEvent, TraceLog
from silverlang.frontend.lexer import Lexer, Token
from silverlang.frontend.parser import Parser, parse_source
from silverlang.ir.compiler import lower_program
from silverlang.pipeline import PipelineArtifacts, build_pipeline
from silverlang.visualization.svg import (
    agent_run_svg,
    large_model_profile_svg,
    ml_principles_comparison_svg,
    network_code_translation_svg,
    neural_network_inspection_svg,
    pipeline_svg,
    trace_svg,
)
from silverlang.vm.runtime import SilverVM, run_source
from silverlang.workbench import (
    NetworkStudy,
    SourceStudy,
    explain_source,
    human_summary,
    teach_network,
)
from silverlang.modeling import ModelPlan, plan_model
from silverlang.ecosystem import (
    DoctorReport,
    ExperimentConfig,
    ExperimentOutcome,
    PackageStatus,
    ecosystem_doctor,
    history_health,
    initialize_project,
    run_experiment,
    stored_runs,
    validate_experiment_report,
)
from silverlang.reporting import experiment_dashboard_html, render_experiment_dashboard

__all__ = [
    "Lexer",
    "NetworkStudy",
    "Parser",
    "SilverVM",
    "SourceStudy",
    "Token",
    "TraceEvent",
    "TraceLog",
    "PipelineArtifacts",
    "build_pipeline",
    "agent_run_svg",
    "large_model_profile_svg",
    "lower_program",
    "ml_principles_comparison_svg",
    "network_code_translation_svg",
    "neural_network_inspection_svg",
    "pipeline_svg",
    "parse_source",
    "run_source",
    "explain_source",
    "human_summary",
    "teach_network",
    "trace_svg",
    "ModelPlan",
    "plan_model",
    "DoctorReport",
    "ExperimentConfig",
    "ExperimentOutcome",
    "PackageStatus",
    "ecosystem_doctor",
    "history_health",
    "initialize_project",
    "run_experiment",
    "stored_runs",
    "validate_experiment_report",
    "compare_experiment_reports",
    "experiment_dashboard_html",
    "render_experiment_dashboard",
]

__version__ = "1.1.0"
