"""Inspectable neural-network structures for Silver.

The goal of this module is not to compete with industrial tensor runtimes. It
defines the portable inspection format that Silver visualizers, agents, and
tests can trust: concrete neurons, concrete weights, concrete activations, and
concrete gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean


@dataclass(frozen=True, slots=True)
class NeuronState:
    """State captured for one neuron during a forward/backward inspection."""

    index: int
    label: str
    value: float
    pre_activation: float
    bias: float
    gradient: float
    activation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "label": self.label,
            "value": round(self.value, 8),
            "pre_activation": round(self.pre_activation, 8),
            "bias": round(self.bias, 8),
            "gradient": round(self.gradient, 8),
            "activation": self.activation,
        }


@dataclass(frozen=True, slots=True)
class WeightedEdge:
    """Directed weighted connection between two inspected neurons."""

    source_layer: str
    source_index: int
    target_layer: str
    target_index: int
    weight: float
    contribution: float

    def to_dict(self) -> dict[str, object]:
        return {
            "source": f"{self.source_layer}[{self.source_index}]",
            "target": f"{self.target_layer}[{self.target_index}]",
            "weight": round(self.weight, 8),
            "contribution": round(self.contribution, 8),
        }


@dataclass(frozen=True, slots=True)
class LayerState:
    """Layer-level collection of neuron states."""

    name: str
    kind: str
    activation_function: str
    neurons: tuple[NeuronState, ...]

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(neuron.value for neuron in self.neurons)

    @property
    def gradients(self) -> tuple[float, ...]:
        return tuple(neuron.gradient for neuron in self.neurons)

    def stats(self) -> dict[str, float | int | str]:
        values = self.values
        gradients = tuple(abs(value) for value in self.gradients)
        return {
            "name": self.name,
            "neurons": len(values),
            "activation_min": min(values) if values else 0.0,
            "activation_mean": fmean(values) if values else 0.0,
            "activation_max": max(values) if values else 0.0,
            "gradient_max_abs": max(gradients) if gradients else 0.0,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "activation_function": self.activation_function,
            "neurons": [neuron.to_dict() for neuron in self.neurons],
            "stats": self.stats(),
        }


@dataclass(frozen=True, slots=True)
class NeuronDetail:
    """Expanded math and connectivity for a selected neuron."""

    layer: str
    index: int
    formula: str
    incoming: tuple[WeightedEdge, ...]
    outgoing: tuple[WeightedEdge, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "neuron": f"{self.layer}[{self.index}]",
            "formula": self.formula,
            "incoming": [edge.to_dict() for edge in self.incoming],
            "outgoing": [edge.to_dict() for edge in self.outgoing],
        }


@dataclass(frozen=True, slots=True)
class NeuralNetworkInspection:
    """Complete inspectable snapshot for a neural-network pass."""

    name: str
    input_names: tuple[str, ...]
    layers: tuple[LayerState, ...]
    edges: tuple[WeightedEdge, ...]
    output_labels: tuple[str, ...]
    target_label: str
    predicted_label: str
    loss: float
    parameter_count: int
    selected_neuron: NeuronDetail

    def layer(self, name: str) -> LayerState:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "input_names": self.input_names,
            "layers": [layer.to_dict() for layer in self.layers],
            "edge_count": len(self.edges),
            "output_labels": self.output_labels,
            "target_label": self.target_label,
            "predicted_label": self.predicted_label,
            "loss": round(self.loss, 8),
            "parameter_count": self.parameter_count,
            "selected_neuron": self.selected_neuron.to_dict(),
        }


def sample_real_neural_network() -> NeuralNetworkInspection:
    """Return a deterministic network inspection with real computed values.

    This is intentionally small enough to render every neuron and every edge,
    while still being an actual forward/backward pass:

    4 biological features -> 6 ReLU neurons -> 5 ReLU neurons -> 3 softmax logits.
    """

    input_names = ("protein_signal", "cell_shape", "dna_damage", "growth_factor")
    input_values = (0.82, 0.37, 0.71, 0.24)
    output_labels = ("benign", "watch", "malignant")
    target_index = 2

    dense_1 = _dense(input_values, layer_index=0, width=6, activation="relu")
    dense_2 = _dense(dense_1.values, layer_index=1, width=5, activation="relu")
    logits = _dense(dense_2.values, layer_index=2, width=3, activation="identity")
    probabilities = _softmax(logits.z_values)
    target_label = output_labels[target_index]
    predicted_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    predicted_label = output_labels[predicted_index]
    loss = -math.log(max(probabilities[target_index], 1e-12))

    output_gradient = tuple(
        probabilities[index] - (1.0 if index == target_index else 0.0)
        for index in range(3)
    )
    dense_2_gradient = _backprop_gradient(
        downstream_gradient=output_gradient,
        downstream_weights=logits.weights,
        pre_activation=dense_2.z_values,
        activation="relu",
    )
    dense_1_gradient = _backprop_gradient(
        downstream_gradient=dense_2_gradient,
        downstream_weights=dense_2.weights,
        pre_activation=dense_1.z_values,
        activation="relu",
    )
    input_gradient = _backprop_gradient(
        downstream_gradient=dense_1_gradient,
        downstream_weights=dense_1.weights,
        pre_activation=input_values,
        activation="identity",
    )

    input_layer = LayerState(
        name="input",
        kind="features",
        activation_function="identity",
        neurons=tuple(
            NeuronState(
                index=index,
                label=input_names[index],
                value=input_values[index],
                pre_activation=input_values[index],
                bias=0.0,
                gradient=input_gradient[index],
                activation="input",
            )
            for index in range(len(input_values))
        ),
    )
    dense_1_layer = _layer_state("dense_1", "hidden", "relu", dense_1, dense_1_gradient)
    dense_2_layer = _layer_state("dense_2", "hidden", "relu", dense_2, dense_2_gradient)
    output_layer = LayerState(
        name="diagnosis",
        kind="classifier",
        activation_function="softmax",
        neurons=tuple(
            NeuronState(
                index=index,
                label=output_labels[index],
                value=probabilities[index],
                pre_activation=logits.z_values[index],
                bias=logits.biases[index],
                gradient=output_gradient[index],
                activation="softmax",
            )
            for index in range(len(probabilities))
        ),
    )

    layer_edges = (
        _edges("input", input_layer.values, "dense_1", dense_1.weights),
        _edges("dense_1", dense_1.values, "dense_2", dense_2.weights),
        _edges("dense_2", dense_2.values, "diagnosis", logits.weights),
    )
    edges = tuple(edge for group in layer_edges for edge in group)

    selected_index = max(
        range(len(dense_1_layer.neurons)),
        key=lambda index: dense_1_layer.neurons[index].value
        + abs(dense_1_layer.neurons[index].gradient),
    )
    incoming = tuple(
        edge
        for edge in edges
        if edge.target_layer == "dense_1" and edge.target_index == selected_index
    )
    outgoing = tuple(
        edge
        for edge in edges
        if edge.source_layer == "dense_1" and edge.source_index == selected_index
    )
    selected = dense_1_layer.neurons[selected_index]
    expression = " + ".join(
        f"{edge.weight:+.4f}*{input_names[edge.source_index]}({input_values[edge.source_index]:.3f})"
        for edge in incoming
    )
    formula = (
        f"z = {selected.bias:+.4f} + {expression}; "
        f"a = relu(z) = {selected.value:.6f}; dLoss/dz = {selected.gradient:+.6f}"
    )

    parameter_count = (
        len(input_values) * len(dense_1.values)
        + len(dense_1.biases)
        + len(dense_1.values) * len(dense_2.values)
        + len(dense_2.biases)
        + len(dense_2.values) * len(probabilities)
        + len(logits.biases)
    )
    return NeuralNetworkInspection(
        name="Silver diagnostic classifier inspection",
        input_names=input_names,
        layers=(input_layer, dense_1_layer, dense_2_layer, output_layer),
        edges=edges,
        output_labels=output_labels,
        target_label=target_label,
        predicted_label=predicted_label,
        loss=loss,
        parameter_count=parameter_count,
        selected_neuron=NeuronDetail(
            layer="dense_1",
            index=selected_index,
            formula=formula,
            incoming=incoming,
            outgoing=outgoing,
        ),
    )


@dataclass(frozen=True, slots=True)
class _DenseComputation:
    values: tuple[float, ...]
    z_values: tuple[float, ...]
    biases: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]


def _dense(
    previous: tuple[float, ...], *, layer_index: int, width: int, activation: str
) -> _DenseComputation:
    weights = tuple(
        tuple(_weight(layer_index, source, target) for target in range(width))
        for source in range(len(previous))
    )
    biases = tuple(_bias(layer_index, target) for target in range(width))
    z_values = tuple(
        biases[target]
        + sum(
            previous[source] * weights[source][target]
            for source in range(len(previous))
        )
        for target in range(width)
    )
    values = tuple(_activate(value, activation) for value in z_values)
    return _DenseComputation(
        values=values, z_values=z_values, biases=biases, weights=weights
    )


def _layer_state(
    name: str,
    kind: str,
    activation_function: str,
    dense: _DenseComputation,
    gradients: tuple[float, ...],
) -> LayerState:
    return LayerState(
        name=name,
        kind=kind,
        activation_function=activation_function,
        neurons=tuple(
            NeuronState(
                index=index,
                label=f"n{index}",
                value=dense.values[index],
                pre_activation=dense.z_values[index],
                bias=dense.biases[index],
                gradient=gradients[index],
                activation=activation_function,
            )
            for index in range(len(dense.values))
        ),
    )


def _edges(
    source_layer: str,
    source_values: tuple[float, ...],
    target_layer: str,
    weights: tuple[tuple[float, ...], ...],
) -> tuple[WeightedEdge, ...]:
    return tuple(
        WeightedEdge(
            source_layer=source_layer,
            source_index=source,
            target_layer=target_layer,
            target_index=target,
            weight=weights[source][target],
            contribution=source_values[source] * weights[source][target],
        )
        for source in range(len(source_values))
        for target in range(len(weights[source]))
    )


def _weight(layer_index: int, source: int, target: int) -> float:
    raw = math.sin((layer_index + 1) * 19 + (source + 1) * 11 + (target + 1) * 7)
    return round(raw * 0.74, 6)


def _bias(layer_index: int, target: int) -> float:
    raw = math.cos((layer_index + 1) * 13 + (target + 1) * 5)
    return round(raw * 0.16, 6)


def _activate(value: float, activation: str) -> float:
    if activation == "relu":
        return max(0.0, value)
    if activation == "identity":
        return value
    raise ValueError(f"unsupported activation {activation!r}")


def _activation_derivative(pre_activation: float, activation: str) -> float:
    if activation == "relu":
        return 1.0 if pre_activation > 0.0 else 0.0
    if activation == "identity":
        return 1.0
    raise ValueError(f"unsupported activation {activation!r}")


def _softmax(values: tuple[float, ...]) -> tuple[float, ...]:
    top = max(values)
    exps = tuple(math.exp(value - top) for value in values)
    denom = sum(exps)
    return tuple(value / denom for value in exps)


def _backprop_gradient(
    *,
    downstream_gradient: tuple[float, ...],
    downstream_weights: tuple[tuple[float, ...], ...],
    pre_activation: tuple[float, ...],
    activation: str,
) -> tuple[float, ...]:
    gradients: list[float] = []
    for source in range(len(pre_activation)):
        weighted = sum(
            downstream_gradient[target] * downstream_weights[source][target]
            for target in range(len(downstream_gradient))
        )
        gradients.append(
            weighted * _activation_derivative(pre_activation[source], activation)
        )
    return tuple(gradients)
