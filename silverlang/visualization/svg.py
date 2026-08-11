"""Small dependency-free SVG renderers for Silver.

These are intentionally plain. Serious tools should be readable before they are
pretty. The visualizers show structure, counts, and execution order without
requiring a browser framework or plotting dependency.
"""

from __future__ import annotations

import html
from typing import Mapping

from silverlang.core.trace import TraceLog
from silverlang.ml.network import LayerState, NeuralNetworkInspection, WeightedEdge
from silverlang.ml.principles import LargeModelProfile, MLPrincipleExample
from silverlang.ml.teaching import NetworkCodeTranslation


def pipeline_svg(artifacts: object) -> str:
    manifest = artifacts.manifest()
    stages = (
        ("Source", manifest["source_digest"][:10]),
        ("Tokens", manifest["token_count"]),
        ("AST", f"{manifest['function_count']} fn"),
        ("IR", manifest["ir_instruction_count"]),
        ("Optimized IR", manifest["optimization"]["after_instructions"]),
        ("Bytecode", manifest["bytecode_instruction_count"]),
        ("VM", manifest["result"]),
        ("Trace", str(manifest["trace_digest"])[:10]),
    )
    width = 980
    height = 210
    gap = 18
    card_width = 104
    y = 72
    parts = [_svg_open(width, height)]
    parts.append("<text x='24' y='34' class='title'>Silver pipeline</text>")
    parts.append(
        "<text x='24' y='56' class='muted'>source -> tokens -> AST -> IR -> bytecode -> trace</text>"
    )
    for index, (label, value) in enumerate(stages):
        x = 24 + index * (card_width + gap)
        parts.append(
            f"<rect x='{x}' y='{y}' width='{card_width}' height='78' rx='10' class='card'/>"
            f"<text x='{x + 12}' y='{y + 30}' class='label'>{_escape(label)}</text>"
            f"<text x='{x + 12}' y='{y + 56}'>{_escape(value)}</text>"
        )
        if index < len(stages) - 1:
            arrow_x = x + card_width + 4
            parts.append(
                f"<line x1='{arrow_x}' y1='{y + 39}' x2='{arrow_x + gap - 8}' y2='{y + 39}' class='line'/>"
                f"<path d='M {arrow_x + gap - 8} {y + 39} l -5 -4 v 8 z' fill='#8fb3ff'/>"
            )
    parts.append(_svg_close())
    return "".join(parts)


def trace_svg(trace: TraceLog) -> str:
    events = trace.events
    row_height = 34
    width = 840
    height = 78 + max(1, len(events)) * row_height
    parts = [_svg_open(width, height)]
    parts.append("<text x='24' y='34' class='title'>Silver execution trace</text>")
    parts.append(
        f"<text x='24' y='56' class='muted'>digest {_escape(trace.digest()[:24])}</text>"
    )
    for index, event in enumerate(events):
        y = 78 + index * row_height
        parts.append(
            f"<rect x='24' y='{y}' width='792' height='24' rx='7' class='row'/>"
            f"<text x='40' y='{y + 17}' class='muted'>{event.index:03d}</text>"
            f"<text x='92' y='{y + 17}'>{_escape(event.kind)}</text>"
            f"<text x='190' y='{y + 17}' class='label'>{_escape(event.name)}</text>"
            f"<text x='350' y='{y + 17}' class='muted'>{_escape(_compact_payload(event.payload))}</text>"
        )
    parts.append(_svg_close())
    return "".join(parts)


def agent_run_svg(run: Mapping[str, object]) -> str:
    steps = tuple(run.get("steps", ()))
    row_height = 42
    width = 860
    height = 88 + max(1, len(steps)) * row_height
    parts = [_svg_open(width, height)]
    parts.append(
        f"<text x='24' y='34' class='title'>Agent run: {_escape(run.get('agent', 'agent'))}</text>"
    )
    parts.append(
        f"<text x='24' y='56' class='muted'>task {_escape(run.get('task', ''))}</text>"
    )
    for index, step in enumerate(steps):
        y = 84 + index * row_height
        parts.append(
            f"<rect x='24' y='{y}' width='812' height='30' rx='8' class='card'/>"
            f"<text x='42' y='{y + 20}' class='muted'>{index:02d}</text>"
            f"<text x='90' y='{y + 20}'>{_escape(step.get('tool', 'tool'))}</text>"
            f"<text x='280' y='{y + 20}' class='muted'>{_escape(_compact_payload(step.get('input', {})))}</text>"
            f"<text x='560' y='{y + 20}' class='muted'>{_escape(_compact_payload(step.get('output', {})))}</text>"
        )
    parts.append(_svg_close())
    return "".join(parts)


def ml_principles_comparison_svg(examples: tuple[MLPrincipleExample, ...]) -> str:
    """Render Silver-vs-Python ML principle examples side by side."""

    width = 1320
    row_height = 210
    height = 88 + row_height * len(examples)
    parts = [_svg_open(width, height)]
    parts.append(
        "<text x='24' y='34' class='title'>Silver vs Python: core ML principles</text>"
    )
    parts.append(
        "<text x='24' y='58' class='muted'>Silver removes wiring; Python keeps the wiring in user code.</text>"
    )
    headers = (("Principle", 28, 210), ("Silver", 250, 470), ("Python", 742, 470))
    for label, x, w in headers:
        parts.append(f"<text x='{x}' y='84' class='label'>{_escape(label)}</text>")
    for index, example in enumerate(examples):
        y = 96 + index * row_height
        parts.append(
            f"<rect x='24' y='{y}' width='1272' height='{row_height - 14}' rx='12' class='card'/>"
        )
        parts.append(
            f"<text x='42' y='{y + 28}' class='label'>{_escape(example.name)}</text>"
        )
        for offset, line in enumerate(_wrap(example.principle, 28)):
            parts.append(
                f"<text x='42' y='{y + 54 + offset * 16}' class='muted'>{_escape(line)}</text>"
            )
        parts.extend(_code_block(example.silver, 250, y + 18, 456, 126))
        parts.extend(_code_block(example.python, 742, y + 18, 456, 126))
        for offset, line in enumerate(_wrap(example.difference, 56)):
            parts.append(
                f"<text x='250' y='{y + 166 + offset * 16}' class='muted'>{_escape(line)}</text>"
            )
    parts.append(_svg_close())
    return "".join(parts)


def large_model_profile_svg(profile: LargeModelProfile) -> str:
    """Render a huge neural network profile without materializing weights."""

    width = 1320
    height = 680
    parts = [_svg_open(width, height)]
    parts.append(f"<text x='24' y='36' class='title'>{_escape(profile.name)}</text>")
    parts.append(
        "<text x='24' y='60' class='muted'>Virtual visualization: validates scale math without allocating parameter memory.</text>"
    )
    stats = (
        ("parameters", _human_count(profile.parameters)),
        ("parameter memory", _human_bytes(profile.parameter_bytes)),
        ("layers", profile.layers),
        ("hidden", profile.hidden),
        ("heads", profile.heads),
        ("shards", profile.shards),
        ("per shard", _human_bytes(profile.bytes_per_shard)),
        ("allocation", "metadata only"),
    )
    for index, (label, value) in enumerate(stats):
        x = 24 + (index % 4) * 318
        y = 88 + (index // 4) * 82
        parts.append(
            f"<rect x='{x}' y='{y}' width='294' height='64' rx='10' class='card'/>"
            f"<text x='{x + 16}' y='{y + 24}' class='muted'>{_escape(label)}</text>"
            f"<text x='{x + 16}' y='{y + 48}' class='label'>{_escape(value)}</text>"
        )

    graph_y = 288
    block_w = 66
    gap = 8
    visible_blocks = min(profile.layers, 14)
    start_x = 54
    parts.append("<text x='24' y='246' class='label'>Transformer depth view</text>")
    parts.append(
        "<text x='24' y='268' class='muted'>Each block below represents a group of layers; labels show virtual parameter scale.</text>"
    )
    for index in range(visible_blocks):
        layer_start = index * profile.layers // visible_blocks + 1
        layer_end = (index + 1) * profile.layers // visible_blocks
        x = start_x + index * (block_w + gap)
        height_scale = 92 + (index % 4) * 16
        y = graph_y + (150 - height_scale)
        parts.append(
            f"<rect x='{x}' y='{y}' width='{block_w}' height='{height_scale}' rx='8' class='card'/>"
            f"<text x='{x + 10}' y='{y + 26}' class='label'>L{layer_start}</text>"
            f"<text x='{x + 10}' y='{y + 44}' class='muted'>to {layer_end}</text>"
            f"<text x='{x + 10}' y='{y + height_scale - 16}' class='muted'>{_human_count(profile.parameters_per_layer)}</text>"
        )
    tail_x = start_x + visible_blocks * (block_w + gap) + 10
    if profile.layers > visible_blocks:
        parts.append(
            f"<text x='{tail_x}' y='{graph_y + 70}' class='label'>... {profile.layers - visible_blocks} more layer groups</text>"
        )

    parts.append("<text x='24' y='510' class='label'>Shard layout</text>")
    shard_width = 10
    shard_gap = 3
    max_shards = min(profile.shards, 96)
    for index in range(max_shards):
        x = 24 + (index % 48) * (shard_width + shard_gap)
        y = 532 + (index // 48) * 26
        parts.append(
            f"<rect x='{x}' y='{y}' width='{shard_width}' height='18' rx='2' fill='currentColor' opacity='0.35'/>"
        )
    parts.append(
        f"<text x='24' y='608' class='muted'>Showing {max_shards} of {profile.shards} shards. "
        f"No tensor of size {_human_bytes(profile.parameter_bytes)} was allocated.</text>"
    )
    parts.append(_svg_close())
    return "".join(parts)


def neural_network_inspection_svg(
    network: NeuralNetworkInspection, *, detail: str = "full"
) -> str:
    """Render a real neuron-level network inspection.

    ``detail="full"`` shows every edge. ``detail="focus"`` keeps the selected
    neuron's local path and dims the rest, which gives a cleaner zoomed-in
    learning view without changing the underlying inspection data.
    """

    if detail not in {"full", "focus"}:
        raise ValueError("detail must be 'full' or 'focus'")

    width = 1580
    height = 1080
    graph_left = 72
    graph_right = 1080
    graph_top = 132
    graph_bottom = 650
    panel_x = 1128
    panel_y = 94
    panel_w = 404
    positions = _layer_positions(
        network.layers, graph_left, graph_right, graph_top, graph_bottom
    )
    max_gradient = max(
        (abs(neuron.gradient) for layer in network.layers for neuron in layer.neurons),
        default=1.0,
    )
    max_gradient = max(max_gradient, 1e-9)
    max_activation = max(
        (abs(neuron.value) for layer in network.layers for neuron in layer.neurons),
        default=1.0,
    )
    max_activation = max(max_activation, 1e-9)
    selected_layer = network.layer(network.selected_neuron.layer)
    selected_neuron = selected_layer.neurons[network.selected_neuron.index]
    focus_edge_keys = _focus_edge_keys(network)
    focus_node_keys = _focus_node_keys(network)
    visible_edges = tuple(
        edge
        for edge in network.edges
        if detail == "full" or _edge_key(edge) in focus_edge_keys
    )

    parts = [_svg_open(width, height)]
    title_prefix = "Focused zoom: " if detail == "focus" else ""
    parts.append(
        f"<text x='24' y='36' class='title'>{_escape(title_prefix + network.name)}</text>"
    )
    subtitle = (
        "Focused zoom view: unrelated edges are hidden and off-path neurons are dimmed."
        if detail == "focus"
        else "Neuron-level view: activations, weighted edges, contributions, gradients, and selected-neuron math."
    )
    parts.append(f"<text x='24' y='60' class='muted'>{_escape(subtitle)}</text>")
    parts.append(
        f"<text x='24' y='86' class='label'>Prediction: {_escape(network.predicted_label)}</text>"
        f"<text x='216' y='86' class='muted'>target {_escape(network.target_label)} | loss {network.loss:.6f} | "
        f"{network.parameter_count} parameters | {len(visible_edges)} of {len(network.edges)} visible weights</text>"
    )

    for layer_index, layer in enumerate(network.layers):
        x = positions[layer.name][0][0]
        header_x = x - 122 if layer_index == len(network.layers) - 1 else x - 34
        parts.append(
            f"<text x='{header_x}' y='{graph_top - 36}' class='label'>{_escape(layer.name)}</text>"
        )
        parts.append(
            f"<text x='{header_x}' y='{graph_top - 16}' class='muted'>"
            f"{_escape(layer.kind)} | {_escape(layer.activation_function)}</text>"
        )

    for edge in visible_edges:
        source = positions[edge.source_layer][edge.source_index]
        target = positions[edge.target_layer][edge.target_index]
        color, stroke_width, opacity = _edge_style(edge.weight, edge.contribution)
        if detail == "focus":
            opacity = min(0.88, opacity + 0.18)
            stroke_width += 1.1
        parts.append(
            f"<line x1='{source[0] + 25}' y1='{source[1]}' x2='{target[0] - 25}' y2='{target[1]}' "
            f"stroke='{color}' stroke-width='{stroke_width:.2f}' opacity='{opacity:.3f}'/>"
        )

    for layer_index, layer in enumerate(network.layers):
        for neuron in layer.neurons:
            x, y = positions[layer.name][neuron.index]
            activation_ratio = min(abs(neuron.value) / max_activation, 1.0)
            gradient_ratio = min(abs(neuron.gradient) / max_gradient, 1.0)
            fill = _activation_color(activation_ratio)
            stroke = _gradient_color(neuron.gradient)
            radius = (
                25
                if (layer.name, neuron.index)
                == (network.selected_neuron.layer, network.selected_neuron.index)
                else 21
            )
            stroke_width = 1.3 + gradient_ratio * 4.2
            node_opacity = 1.0
            if detail == "focus" and (layer.name, neuron.index) not in focus_node_keys:
                node_opacity = 0.26
            if layer.kind == "features":
                label = f"x{neuron.index}"
                descriptor = neuron.label
            elif layer.kind == "classifier":
                label = f"y{neuron.index}"
                descriptor = neuron.label
            else:
                label = f"n{neuron.index}"
                descriptor = ""
            info_x = x - 122 if layer_index == len(network.layers) - 1 else x + 34
            parts.append(f"<g opacity='{node_opacity:.2f}'>")
            parts.append(
                f"<circle cx='{x}' cy='{y}' r='{radius}' fill='{fill}' stroke='{stroke}' "
                f"stroke-width='{stroke_width:.2f}'/>"
            )
            if descriptor:
                parts.append(
                    f"<text x='{info_x}' y='{y - 24}' class='label'>{_escape(descriptor)}</text>"
                )
            parts.append(
                f"<text x='{x}' y='{y + 4}' text-anchor='middle' class='mono'>{_escape(label)}</text>"
                f"<text x='{info_x}' y='{y - 6}' class='muted'>a={neuron.value:.4f}</text>"
                f"<text x='{info_x}' y='{y + 12}' class='muted'>g={neuron.gradient:+.4f}</text>"
            )
            parts.append("</g>")

    parts.append(
        f"<rect x='{panel_x}' y='{panel_y}' width='{panel_w}' height='736' rx='16' class='card'/>"
    )
    parts.append(
        f"<text x='{panel_x + 22}' y='{panel_y + 34}' class='label'>Selected neuron</text>"
    )
    parts.append(
        f"<text x='{panel_x + 22}' y='{panel_y + 58}'>{_escape(network.selected_neuron.layer)}"
        f"[{network.selected_neuron.index}]</text>"
    )
    metrics = (
        ("activation", f"{selected_neuron.value:.6f}"),
        ("pre-activation", f"{selected_neuron.pre_activation:.6f}"),
        ("bias", f"{selected_neuron.bias:+.6f}"),
        ("gradient", f"{selected_neuron.gradient:+.6f}"),
    )
    for index, (label, value) in enumerate(metrics):
        x = panel_x + 22 + (index % 2) * 188
        y = panel_y + 84 + (index // 2) * 56
        parts.append(
            f"<rect x='{x}' y='{y}' width='166' height='42' rx='9' class='row'/>"
            f"<text x='{x + 12}' y='{y + 17}' class='muted'>{_escape(label)}</text>"
            f"<text x='{x + 12}' y='{y + 34}' class='mono'>{_escape(value)}</text>"
        )

    parts.append(
        f"<text x='{panel_x + 22}' y='{panel_y + 214}' class='label'>Forward equation</text>"
    )
    for index, line in enumerate(_wrap(network.selected_neuron.formula, 54)[:6]):
        parts.append(
            f"<text x='{panel_x + 22}' y='{panel_y + 238 + index * 17}' class='muted'>{_escape(line)}</text>"
        )

    parts.append(
        f"<text x='{panel_x + 22}' y='{panel_y + 360}' class='label'>Strongest incoming contributions</text>"
    )
    for index, edge in enumerate(
        _top_edges(network.selected_neuron.incoming, by="contribution", limit=4)
    ):
        y = panel_y + 386 + index * 22
        parts.append(
            f"<text x='{panel_x + 22}' y='{y}' class='mono'>"
            f"{_escape(edge.source_layer)}[{edge.source_index}] -> w {edge.weight:+.4f}, c {edge.contribution:+.4f}</text>"
        )

    parts.append(
        f"<text x='{panel_x + 22}' y='{panel_y + 494}' class='label'>Strongest outgoing weights</text>"
    )
    for index, edge in enumerate(
        _top_edges(network.selected_neuron.outgoing, by="weight", limit=4)
    ):
        y = panel_y + 520 + index * 22
        parts.append(
            f"<text x='{panel_x + 22}' y='{y}' class='mono'>"
            f"to {_escape(edge.target_layer)}[{edge.target_index}] -> w {edge.weight:+.4f}</text>"
        )

    output_y = 704
    parts.append(
        f"<text x='{panel_x}' y='{output_y}' class='label'>Classifier probabilities</text>"
    )
    output_layer = network.layers[-1]
    for index, neuron in enumerate(output_layer.neurons):
        y = output_y + 22 + index * 30
        bar_w = int(230 * neuron.value)
        parts.append(
            f"<text x='{panel_x}' y='{y + 15}' class='muted'>{_escape(neuron.label)}</text>"
            f"<rect x='{panel_x + 92}' y='{y}' width='230' height='16' rx='8' class='row'/>"
            f"<rect x='{panel_x + 92}' y='{y}' width='{bar_w}' height='16' rx='8' fill='#9fc6ff' opacity='0.72'/>"
            f"<text x='{panel_x + 336}' y='{y + 14}' class='mono'>{neuron.value:.4f}</text>"
        )

    legend_y = 688
    parts.append("<text x='72' y='688' class='label'>Encoding</text>")
    legend = (
        ("positive weight", "#8fb3ff"),
        ("negative weight", "#ffb86c"),
        ("activation fill", "#9fc6ff"),
        ("gradient ring", "#d8a8ff"),
    )
    for index, (label, color) in enumerate(legend):
        x = 72 + index * 196
        parts.append(
            f"<circle cx='{x}' cy='{legend_y + 30}' r='10' fill='{color}' opacity='0.78'/>"
            f"<text x='{x + 18}' y='{legend_y + 35}' class='muted'>{_escape(label)}</text>"
        )

    table_y = 858
    parts.append(
        f"<rect x='24' y='{table_y}' width='1508' height='164' rx='16' class='card'/>"
    )
    parts.append(
        f"<text x='48' y='{table_y + 34}' class='label'>Layer statistics</text>"
    )
    stat_headers = (
        ("layer", 48),
        ("neurons", 300),
        ("activation min", 442),
        ("activation mean", 632),
        ("activation max", 842),
        ("max abs gradient", 1052),
    )
    for label, x in stat_headers:
        parts.append(
            f"<text x='{x}' y='{table_y + 66}' class='muted'>{_escape(label)}</text>"
        )
    for index, layer in enumerate(network.layers):
        stats = layer.stats()
        y = table_y + 94 + index * 24
        values = (
            layer.name,
            str(stats["neurons"]),
            f"{stats['activation_min']:.6f}",
            f"{stats['activation_mean']:.6f}",
            f"{stats['activation_max']:.6f}",
            f"{stats['gradient_max_abs']:.6f}",
        )
        for value, (_, x) in zip(values, stat_headers):
            klass = "label" if x == 48 else "mono"
            parts.append(
                f"<text x='{x}' y='{y}' class='{klass}'>{_escape(value)}</text>"
            )

    parts.append(_svg_close())
    return "".join(parts)


def network_code_translation_svg(translation: NetworkCodeTranslation) -> str:
    """Render Silver-to-Python teaching code for an inspected network."""

    width = 1500
    height = 1080
    parts = [_svg_open(width, height)]
    parts.append(
        f"<text x='24' y='36' class='title'>{_escape(translation.title)}</text>"
    )
    parts.append(
        "<text x='24' y='60' class='muted'>Same model, shown as high-level Silver intent and explicit Python loop math.</text>"
    )
    parts.extend(
        _code_panel("Silver model intent", translation.silver, 24, 96, 700, 548, 86)
    )
    parts.extend(
        _code_panel("Python equivalent", translation.python, 776, 96, 700, 548, 82)
    )
    parts.extend(
        _code_panel(
            "Selected neuron expanded",
            translation.selected_neuron,
            24,
            682,
            700,
            258,
            82,
        )
    )
    parts.append(
        "<rect x='776' y='682' width='700' height='258' rx='14' class='card'/>"
    )
    parts.append("<text x='800' y='716' class='label'>Learning notes</text>")
    for index, note in enumerate(translation.notes):
        y = 746 + index * 48
        parts.append(
            f"<circle cx='807' cy='{y - 4}' r='5' fill='#9fc6ff' opacity='0.8'/>"
        )
        for offset, line in enumerate(_wrap(note, 74)[:2]):
            parts.append(
                f"<text x='824' y='{y + offset * 16}' class='muted'>{_escape(line)}</text>"
            )
    parts.append("<text x='24' y='1002' class='label'>Output contract</text>")
    parts.append(
        "<text x='24' y='1028' class='muted'>The translation is generated from inspected neuron state, so docs, agents, and visuals can teach the exact run.</text>"
    )
    parts.append(_svg_close())
    return "".join(parts)


def _compact_payload(payload: object) -> str:
    if not isinstance(payload, Mapping):
        return str(payload)
    items = [f"{key}={value!r}" for key, value in payload.items()]
    text = ", ".join(items)
    return text[:86] + ("..." if len(text) > 86 else "")


def _edge_key(edge: WeightedEdge) -> tuple[str, int, str, int]:
    return (edge.source_layer, edge.source_index, edge.target_layer, edge.target_index)


def _focus_edge_keys(
    network: NeuralNetworkInspection,
) -> set[tuple[str, int, str, int]]:
    return {
        _edge_key(edge)
        for edge in (
            *network.selected_neuron.incoming,
            *network.selected_neuron.outgoing,
        )
    }


def _focus_node_keys(network: NeuralNetworkInspection) -> set[tuple[str, int]]:
    nodes = {(network.selected_neuron.layer, network.selected_neuron.index)}
    for edge in (*network.selected_neuron.incoming, *network.selected_neuron.outgoing):
        nodes.add((edge.source_layer, edge.source_index))
        nodes.add((edge.target_layer, edge.target_index))
    return nodes


def _layer_positions(
    layers: tuple[LayerState, ...],
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> dict[str, dict[int, tuple[int, int]]]:
    positions: dict[str, dict[int, tuple[int, int]]] = {}
    span_x = right - left
    for layer_index, layer in enumerate(layers):
        x = int(left + (span_x * layer_index / max(1, len(layers) - 1)))
        count = len(layer.neurons)
        if count == 1:
            ys = ((top + bottom) // 2,)
        else:
            desired_span = min(bottom - top, (count - 1) * 78)
            start = int((top + bottom) / 2 - desired_span / 2)
            ys = tuple(
                int(start + desired_span * index / (count - 1))
                for index in range(count)
            )
        positions[layer.name] = {index: (x, ys[index]) for index in range(count)}
    return positions


def _edge_style(weight: float, contribution: float) -> tuple[str, float, float]:
    color = "#8fb3ff" if weight >= 0.0 else "#ffb86c"
    stroke_width = 0.65 + min(abs(weight) / 0.74, 1.0) * 3.45
    opacity = 0.13 + min(abs(contribution) / 0.75, 1.0) * 0.52
    return color, stroke_width, opacity


def _activation_color(ratio: float) -> str:
    return _lerp_color((24, 28, 36), (160, 198, 255), _clamp(ratio))


def _gradient_color(gradient: float) -> str:
    ratio = min(abs(gradient) * 2.4, 1.0)
    if gradient >= 0.0:
        return _lerp_color((72, 82, 99), (107, 229, 188), ratio)
    return _lerp_color((72, 82, 99), (216, 168, 255), ratio)


def _top_edges(edges: tuple[object, ...], *, by: str, limit: int) -> tuple[object, ...]:
    if by == "contribution":
        return tuple(
            sorted(edges, key=lambda edge: abs(edge.contribution), reverse=True)[:limit]
        )
    if by == "weight":
        return tuple(
            sorted(edges, key=lambda edge: abs(edge.weight), reverse=True)[:limit]
        )
    raise ValueError(by)


def _lerp_color(
    start: tuple[int, int, int], end: tuple[int, int, int], ratio: float
) -> str:
    ratio = _clamp(ratio)
    red = round(start[0] + (end[0] - start[0]) * ratio)
    green = round(start[1] + (end[1] - start[1]) * ratio)
    blue = round(start[2] + (end[2] - start[2]) * ratio)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _code_block(text: str, x: int, y: int, width: int, height: int) -> list[str]:
    parts = [
        f"<rect x='{x}' y='{y}' width='{width}' height='{height}' rx='8' class='row'/>"
    ]
    for index, line in enumerate(_wrap_code(text, 58)[:7]):
        parts.append(
            f"<text x='{x + 14}' y='{y + 24 + index * 15}' class='mono'>{_escape(line)}</text>"
        )
    return parts


def _code_panel(
    label: str, text: str, x: int, y: int, width: int, height: int, wrap_width: int
) -> list[str]:
    parts = [
        f"<rect x='{x}' y='{y}' width='{width}' height='{height}' rx='14' class='card'/>"
    ]
    parts.append(
        f"<text x='{x + 24}' y='{y + 34}' class='label'>{_escape(label)}</text>"
    )
    line_limit = max(1, (height - 64) // 17)
    for index, line in enumerate(_wrap_code(text, wrap_width)[:line_limit]):
        parts.append(
            f"<text x='{x + 24}' y='{y + 64 + index * 17}' class='mono'>{_escape(line)}</text>"
        )
    return parts


def _wrap(text: object, width: int) -> tuple[str, ...]:
    words = str(text).split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return tuple(lines or ("",))


def _wrap_code(text: str, width: int) -> tuple[str, ...]:
    lines: list[str] = []
    for raw in text.strip().splitlines():
        while len(raw) > width:
            lines.append(raw[:width])
            raw = raw[width:]
        lines.append(raw)
    return tuple(lines)


def _human_count(value: int) -> str:
    units = (
        ("T", 1_000_000_000_000),
        ("B", 1_000_000_000),
        ("M", 1_000_000),
        ("K", 1_000),
    )
    for suffix, scale in units:
        if abs(value) >= scale:
            return f"{value / scale:.2f}{suffix}"
    return str(value)


def _human_bytes(value: int) -> str:
    units = (
        ("TB", 1_000_000_000_000),
        ("GB", 1_000_000_000),
        ("MB", 1_000_000),
        ("KB", 1_000),
    )
    for suffix, scale in units:
        if abs(value) >= scale:
            return f"{value / scale:.2f} {suffix}"
    return f"{value} B"


def _svg_open(width: int, height: int) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}'>"
        "<style>"
        "svg{background:#0f1115;color:#edf0f5;font-family:Inter,Arial,sans-serif}"
        ".title{font-size:20px;font-weight:700;fill:#f4f7fb}"
        "text{font-size:13px;fill:#edf0f5}"
        ".muted{fill:#9aa4b2;font-size:12px}"
        ".label{fill:#b8c7ff;font-weight:650}"
        ".mono{font-family:Menlo,Consolas,monospace;font-size:12px;fill:#edf0f5}"
        ".card{fill:#171b22;stroke:#2d3440;stroke-width:1}"
        ".row{fill:#151922;stroke:#252c36;stroke-width:1}"
        ".line{stroke:#8fb3ff;stroke-width:2}"
        "</style>"
    )


def _svg_close() -> str:
    return "</svg>"


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)
