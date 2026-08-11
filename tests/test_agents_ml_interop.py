from silverlang.agents.runtime import Agent
from silverlang.interop.contracts import cpp_agent, java_agent, python_agent
from silverlang.ml.principles import (
    core_ml_principles,
    one_terabyte_parameter_memory_profile,
    one_trillion_parameter_profile,
)
from silverlang.ml.network import sample_real_neural_network
from silverlang.ml.teaching import translate_network_for_learning
from silverlang.ml.tensor import Tensor, matmul, softmax
from silverlang.ml.tiny_gpt import TinyGPT
from silverlang.visualization.svg import (
    large_model_profile_svg,
    ml_principles_comparison_svg,
    network_code_translation_svg,
    neural_network_inspection_svg,
)


def test_agent_runtime_is_deterministic_for_same_task():
    def echo(payload):
        return {"seen": payload["task"], "step": payload["step"]}

    first = Agent("researcher", "inspect", {"memory.lookup": echo}).run(
        "protein", max_steps=2
    )
    second = Agent("researcher", "inspect", {"memory.lookup": echo}).run(
        "protein", max_steps=2
    )

    assert first["digest"] == second["digest"]
    assert first["steps"][0]["tool"] == "memory.lookup"
    assert first["steps"][0]["reason"] == "round-robin deterministic tool selection"


def test_agent_execute_explains_replays_and_visualizes():
    def echo(payload):
        return {"seen": payload["task"], "step": payload["step"]}

    agent = Agent("researcher", "inspect", {"memory.lookup": echo})
    run = agent.execute("protein", max_steps=2)

    assert "because round-robin" in run.explain()
    assert run.visualize().startswith("<svg")
    assert Agent("researcher", "inspect", {"memory.lookup": echo}).replay_matches(
        "protein", max_steps=2
    )


def test_tensor_core_and_softmax_are_dependency_free():
    left = Tensor.matrix([[1, 2], [3, 4]])
    right = Tensor.matrix([[5], [6]])

    assert matmul(left, right).data == (17.0, 39.0)
    assert round(sum(softmax([1, 2, 3])), 8) == 1.0


def test_tiny_gpt_generation_has_trace_digest():
    result = TinyGPT(vocab=64, hidden=8, layers=2).generate("AI", steps=3)

    assert len(result["tokens"]) == 5
    assert result["trace"]["digest"]


def test_agent_contracts_cover_python_cpp_and_java():
    assert python_agent("p", ("tool",)).to_dict()["language"] == "python"
    assert cpp_agent("c", ("tool",)).to_dict()["metadata"]["abi"] == "silver_agent_v1"
    assert (
        java_agent("j", ("tool",)).to_dict()["metadata"]["interface"]
        == "dev.silver.Agent"
    )


def test_core_ml_principles_render_side_by_side():
    examples = core_ml_principles()
    svg = ml_principles_comparison_svg(examples)

    assert len(examples) >= 5
    assert examples[0].silver.startswith("dataset")
    assert "Python" in svg
    assert svg.startswith("<svg")


def test_large_model_visualization_is_virtual_for_tb_and_trillion_scale():
    tb_profile = one_terabyte_parameter_memory_profile()
    trillion_profile = one_trillion_parameter_profile()

    assert tb_profile.parameter_bytes == 1_000_000_000_000
    assert tb_profile.parameters == 500_000_000_000
    assert trillion_profile.parameters == 1_000_000_000_000
    assert trillion_profile.parameter_bytes == 2_000_000_000_000
    assert tb_profile.to_dict()["allocation_mode"] == "virtual_metadata_only"
    assert large_model_profile_svg(tb_profile).startswith("<svg")
    assert large_model_profile_svg(trillion_profile).startswith("<svg")


def test_neural_network_visualization_uses_real_neuron_state():
    network = sample_real_neural_network()
    svg = neural_network_inspection_svg(network)
    focus_svg = neural_network_inspection_svg(network, detail="focus")

    assert network.parameter_count == 83
    assert len(network.edges) == 69
    assert network.predicted_label in network.output_labels
    assert network.selected_neuron.incoming
    assert network.selected_neuron.outgoing
    assert "Selected neuron" in svg
    assert "gradient ring" in svg
    assert "Forward equation" in svg
    assert "dLoss/dz" in svg
    assert f"{network.selected_neuron.layer}[{network.selected_neuron.index}]" in svg
    assert svg.startswith("<svg")
    assert "Focused zoom view" in focus_svg
    assert focus_svg.count("<line") == len(network.selected_neuron.incoming) + len(
        network.selected_neuron.outgoing
    )
    assert focus_svg.count("<line") < svg.count("<line")


def test_network_code_translation_teaches_silver_and_python_views():
    network = sample_real_neural_network()
    translation = translate_network_for_learning(network)
    svg = network_code_translation_svg(translation)

    assert "model DiagnosticClassifier" in translation.silver
    assert "trace neuron dense_1" in translation.silver
    assert "def forward" in translation.python
    assert "contribution" in translation.selected_neuron
    assert "Silver model intent" in svg
    assert "Python equivalent" in svg
    assert svg.startswith("<svg")
