"""Learning-oriented translations for inspected Silver ML graphs."""

from __future__ import annotations

from dataclasses import dataclass

from silverlang.ml.network import NeuralNetworkInspection


@dataclass(frozen=True, slots=True)
class NetworkCodeTranslation:
    """Code snippets that teach the same inspected model at two levels."""

    title: str
    silver: str
    python: str
    selected_neuron: str
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "silver": self.silver,
            "python": self.python,
            "selected_neuron": self.selected_neuron,
            "notes": self.notes,
        }


def translate_network_for_learning(
    network: NeuralNetworkInspection,
) -> NetworkCodeTranslation:
    """Translate an inspected network into concise teaching code.

    The generated snippets are intentionally explicit. Silver shows the desired
    high-level language shape; Python shows the same execution without hiding
    dense-layer math behind a framework.
    """

    input_layer = network.layers[0]
    hidden_layers = network.layers[1:-1]
    output_layer = network.layers[-1]
    selected = network.layer(network.selected_neuron.layer).neurons[
        network.selected_neuron.index
    ]
    feature_names = ", ".join(neuron.label for neuron in input_layer.neurons)
    label_names = ", ".join(f'"{label}"' for label in network.output_labels)
    silver_layers = "\n".join(
        f"    {layer.name} = dense(width={len(layer.neurons)}, activation={layer.activation_function})"
        for layer in hidden_layers
    )
    silver = f"""
model DiagnosticClassifier:
    inputs {feature_names}
{silver_layers}
    labels [{label_names}]
    diagnosis = dense(width={len(output_layer.neurons)}, activation=softmax)

    trace neuron {network.selected_neuron.layer}[{network.selected_neuron.index}]:
        show activation, bias, gradient
        show strongest incoming contributions
        show strongest outgoing weights
""".strip()

    python = f"""
import math

def relu(x):
    return max(0.0, x)

def softmax(values):
    top = max(values)
    exp = [math.exp(value - top) for value in values]
    total = sum(exp)
    return [value / total for value in exp]

def dense(prev, weights, biases, activation):
    out = []
    for j, bias in enumerate(biases):
        z = bias
        for i, value in enumerate(prev):
            z += value * weights[i][j]
        out.append(activation(z))
    return out

def forward(x, W1, b1, W2, b2, W3, b3):
    h1 = dense(x, W1, b1, relu)
    h2 = dense(h1, W2, b2, relu)
    logits = dense(h2, W3, b3, lambda z: z)
    return softmax(logits)
""".strip()

    selected_python = _selected_neuron_python(network)
    notes = (
        "Full view shows every weight; focused zoom hides unrelated edges and keeps the selected path readable.",
        "A dense neuron computes z = bias + sum(input_i * weight_i), then applies its activation function.",
        f"The selected neuron output is {selected.value:.6f}; its gradient is {selected.gradient:+.6f}.",
        "The Silver snippet is the learning-level model intent; the Python snippet exposes the equivalent loop math.",
    )
    return NetworkCodeTranslation(
        title="Diagnostic classifier learning translation",
        silver=silver,
        python=python,
        selected_neuron=selected_python,
        notes=notes,
    )


def _selected_neuron_python(network: NeuralNetworkInspection) -> str:
    input_layer = network.layers[0]
    selected = network.layer(network.selected_neuron.layer).neurons[
        network.selected_neuron.index
    ]
    lines = [
        f"# {network.selected_neuron.layer}[{network.selected_neuron.index}] expanded",
        f"z = {selected.bias:+.6f}",
    ]
    for edge in network.selected_neuron.incoming:
        source = input_layer.neurons[edge.source_index]
        lines.append(
            f"z += {edge.weight:+.6f} * {source.label}  # contribution {edge.contribution:+.6f}"
        )
    lines.extend(
        (
            "activation = max(0.0, z)",
            f"gradient = {selected.gradient:+.6f}",
        )
    )
    return "\n".join(lines)
