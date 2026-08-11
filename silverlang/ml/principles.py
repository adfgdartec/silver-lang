"""Core ML principles Silver wants to make native.

The goal is not to hide ML. The goal is to remove repetitive wiring while
keeping the important pieces visible: data contract, model graph, loss,
optimizer, training, evaluation, trace, and agent workflow.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MLPrincipleExample:
    """One side-by-side Silver/Python comparison."""

    name: str
    principle: str
    silver: str
    python: str
    difference: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "principle": self.principle,
            "silver": self.silver,
            "python": self.python,
            "difference": self.difference,
        }


@dataclass(frozen=True, slots=True)
class LargeModelProfile:
    """Virtual profile for a huge model without allocating its parameters."""

    name: str
    parameters: int
    bytes_per_parameter: int
    layers: int
    hidden: int
    heads: int
    experts: int = 0
    sequence: int = 4096
    shards: int = 1

    @classmethod
    def from_memory_budget(
        cls,
        name: str,
        *,
        parameter_bytes: int,
        bytes_per_parameter: int = 2,
        layers: int = 96,
        hidden: int = 12288,
        heads: int = 96,
        experts: int = 0,
        sequence: int = 4096,
        shards: int = 512,
    ) -> "LargeModelProfile":
        return cls(
            name=name,
            parameters=parameter_bytes // bytes_per_parameter,
            bytes_per_parameter=bytes_per_parameter,
            layers=layers,
            hidden=hidden,
            heads=heads,
            experts=experts,
            sequence=sequence,
            shards=shards,
        )

    @property
    def parameter_bytes(self) -> int:
        return self.parameters * self.bytes_per_parameter

    @property
    def bytes_per_shard(self) -> int:
        return self.parameter_bytes // max(1, self.shards)

    @property
    def parameters_per_layer(self) -> int:
        return self.parameters // max(1, self.layers)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.ml.large_model_profile/diamond-1",
            "name": self.name,
            "parameters": self.parameters,
            "bytes_per_parameter": self.bytes_per_parameter,
            "parameter_bytes": self.parameter_bytes,
            "layers": self.layers,
            "hidden": self.hidden,
            "heads": self.heads,
            "experts": self.experts,
            "sequence": self.sequence,
            "shards": self.shards,
            "bytes_per_shard": self.bytes_per_shard,
            "parameters_per_layer": self.parameters_per_layer,
            "allocation_mode": "virtual_metadata_only",
        }


def core_ml_principles() -> tuple[MLPrincipleExample, ...]:
    """Return the ML ideas Silver should make explicit in syntax and traces."""

    return (
        MLPrincipleExample(
            "data_contract",
            "Features, labels, split policy, and schema should be declared before training.",
            """dataset cancer:
    feature age: float
    feature protein_panel: tensor[128]
    label diagnosis: class[benign, malignant]
    split patient_id train 0.8 valid 0.1 test 0.1""",
            """schema = {
    "age": float,
    "protein_panel": (128,),
    "diagnosis": ["benign", "malignant"],
}
train, valid, test = split_by_patient(rows, ratios=(0.8, 0.1, 0.1))""",
            "Silver makes leakage-sensitive split policy part of the program.",
        ),
        MLPrincipleExample(
            "model_graph",
            "The model graph should be visible before it is trained.",
            """model classifier:
    input protein_panel
    dense 512 relu
    dense 128 relu
    dense 2 softmax
    trace activations""",
            """layers = [
    Dense(128, 512), ReLU(),
    Dense(512, 128), ReLU(),
    Dense(128, 2), Softmax(),
]""",
            "Silver treats architecture and activation tracing as language artifacts.",
        ),
        MLPrincipleExample(
            "training_loop",
            "Training should expose loss, gradients, optimizer state, and checkpoints.",
            """train classifier on cancer:
    loss cross_entropy
    optimizer adam lr 0.0003
    epochs 20
    checkpoint every 1
    trace gradients""",
            """for epoch in range(20):
    for xb, yb in loader:
        loss = cross_entropy(model(xb), yb)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    save_checkpoint(model, optimizer, epoch)""",
            "Silver removes boilerplate while preserving the execution trace.",
        ),
        MLPrincipleExample(
            "evaluation",
            "Metrics, calibration, and slices should be first-class review artifacts.",
            """evaluate classifier:
    metric accuracy
    metric auroc
    calibration 10 bins
    slice by hospital_id
    export report""",
            """pred = model.predict(valid_x)
report = {
    "accuracy": accuracy(y, pred),
    "auroc": auroc(y, prob),
    "calibration": calibration_bins(y, prob, 10),
    "slices": slice_metrics(y, prob, hospital_id),
}""",
            "Silver bakes review evidence into the pipeline instead of a notebook side quest.",
        ),
        MLPrincipleExample(
            "agentic_pipeline",
            "Agents should have bounded plans, tool calls, memory diffs, and replay digests.",
            """agent reviewer:
    goal "inspect failed slices"
    tool metrics.read
    tool model.patch
    max_steps 4
    replay deterministic""",
            """agent = Agent(
    goal="inspect failed slices",
    tools=[metrics_read, model_patch],
    max_steps=4,
)
result = agent.run(report)""",
            "Silver makes agent control flow inspectable instead of hiding it in callbacks.",
        ),
    )


def one_terabyte_parameter_memory_profile() -> LargeModelProfile:
    """A 1 TB parameter-memory profile at fp16/bfloat16 precision."""

    return LargeModelProfile.from_memory_budget(
        "one_terabyte_parameter_memory_transformer",
        parameter_bytes=1_000_000_000_000,
        bytes_per_parameter=2,
        layers=96,
        hidden=12288,
        heads=96,
        experts=0,
        sequence=4096,
        shards=512,
    )


def one_trillion_parameter_profile() -> LargeModelProfile:
    """A virtual one-trillion-parameter transformer profile."""

    return LargeModelProfile(
        "one_trillion_parameter_transformer",
        parameters=1_000_000_000_000,
        bytes_per_parameter=2,
        layers=128,
        hidden=18432,
        heads=128,
        experts=0,
        sequence=8192,
        shards=1024,
    )
