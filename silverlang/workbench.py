"""Human-first workflows on top of the Silver core.

The compiler modules expose the machinery. This module is the desk you actually
work at: run the source, get the trace, make the visuals, and teach the model
without wiring every low-level call by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from silverlang.ml.network import NeuralNetworkInspection, sample_real_neural_network
from silverlang.ml.teaching import (
    NetworkCodeTranslation,
    translate_network_for_learning,
)
from silverlang.pipeline import PipelineArtifacts, build_pipeline
from silverlang.visualization.svg import (
    network_code_translation_svg,
    neural_network_inspection_svg,
)


@dataclass(frozen=True, slots=True)
class SourceStudy:
    """Everything worth seeing after compiling one Silver source string."""

    artifacts: PipelineArtifacts
    pipeline_svg: str
    trace_svg: str | None

    def summary(self) -> dict[str, object]:
        manifest = self.artifacts.manifest()
        return {
            "result": manifest["result"],
            "tokens": manifest["token_count"],
            "functions": manifest["function_count"],
            "agents": manifest["agent_count"],
            "models": manifest["model_count"],
            "trace_digest": manifest["trace_digest"],
            "bytecode_sha256": manifest["bytecode_sha256"],
        }

    def write(self, directory: str | Path) -> dict[str, Path]:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        outputs = {
            "manifest": target / "manifest.json",
            "pipeline": target / "pipeline.svg",
        }
        outputs["manifest"].write_text(
            self.artifacts.to_json() + "\n", encoding="utf-8"
        )
        outputs["pipeline"].write_text(self.pipeline_svg + "\n", encoding="utf-8")
        if self.trace_svg is not None:
            outputs["trace"] = target / "trace.svg"
            outputs["trace"].write_text(self.trace_svg + "\n", encoding="utf-8")
        return outputs


@dataclass(frozen=True, slots=True)
class NetworkStudy:
    """A neural-network inspection with both expert and learner views."""

    network: NeuralNetworkInspection
    translation: NetworkCodeTranslation
    full_svg: str
    focus_svg: str
    code_svg: str

    def summary(self) -> dict[str, object]:
        selected = self.network.layer(self.network.selected_neuron.layer).neurons[
            self.network.selected_neuron.index
        ]
        return {
            "prediction": self.network.predicted_label,
            "target": self.network.target_label,
            "loss": round(self.network.loss, 8),
            "parameters": self.network.parameter_count,
            "visible_weights": len(self.network.edges),
            "selected_neuron": f"{self.network.selected_neuron.layer}[{self.network.selected_neuron.index}]",
            "selected_activation": round(selected.value, 8),
            "selected_gradient": round(selected.gradient, 8),
        }

    def write(self, directory: str | Path) -> dict[str, Path]:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        outputs = {
            "full": target / "network-full.svg",
            "focus": target / "network-focus.svg",
            "code": target / "network-code.svg",
        }
        outputs["full"].write_text(self.full_svg + "\n", encoding="utf-8")
        outputs["focus"].write_text(self.focus_svg + "\n", encoding="utf-8")
        outputs["code"].write_text(self.code_svg + "\n", encoding="utf-8")
        return outputs


def explain_source(source: str, *, execute: bool = True) -> SourceStudy:
    """Compile one Silver program and return the views people actually inspect."""

    artifacts = build_pipeline(source, execute=execute)
    return SourceStudy(
        artifacts=artifacts,
        pipeline_svg=artifacts.visualize("pipeline"),
        trace_svg=artifacts.visualize("trace") if execute else None,
    )


def teach_network(network: NeuralNetworkInspection | None = None) -> NetworkStudy:
    """Create full, focused, and code-level views for a neural network."""

    inspected = network or sample_real_neural_network()
    translation = translate_network_for_learning(inspected)
    return NetworkStudy(
        network=inspected,
        translation=translation,
        full_svg=neural_network_inspection_svg(inspected),
        focus_svg=neural_network_inspection_svg(inspected, detail="focus"),
        code_svg=network_code_translation_svg(translation),
    )


def human_summary(study: SourceStudy | NetworkStudy | Mapping[str, object]) -> str:
    """Turn a Silver study summary into a short, readable status line."""

    payload = (
        study.summary()
        if isinstance(study, (SourceStudy, NetworkStudy))
        else dict(study)
    )
    if "prediction" in payload:
        return (
            f"prediction={payload['prediction']} target={payload['target']} "
            f"loss={payload['loss']} selected={payload['selected_neuron']}"
        )
    return (
        f"result={payload['result']} tokens={payload['tokens']} "
        f"functions={payload['functions']} trace={payload['trace_digest']}"
    )
