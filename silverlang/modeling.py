"""Silver-native model plans that can be handed to any runtime adapter."""

from dataclasses import dataclass
from typing import Any, Dict

from silverlang.frontend.ast import ModelDef


@dataclass(frozen=True)
class ModelPlan:
    name: str
    architecture: str
    vocab_size: int
    hidden_size: int
    layers: int
    task: str = "language_modeling"
    options: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "architecture": self.architecture, "task": self.task,
                "config": {"vocab_size": self.vocab_size, "hidden_size": self.hidden_size,
                            "layers": self.layers, **(self.options or {})}}


def plan_model(model: ModelDef, *, architecture: str = "transformer", task: str = "language_modeling") -> ModelPlan:
    if architecture not in ("transformer", "custom"):
        raise ValueError("unsupported Silver model architecture")
    return ModelPlan(model.name, architecture, model.vocab, model.hidden, model.layers, task, dict(model.metadata))
