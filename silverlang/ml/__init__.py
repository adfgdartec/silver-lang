"""Silver dependency-free ML primitives."""

from silverlang.ml.principles import (
    LargeModelProfile,
    MLPrincipleExample,
    core_ml_principles,
    one_terabyte_parameter_memory_profile,
    one_trillion_parameter_profile,
)
from silverlang.ml.network import (
    LayerState,
    NeuralNetworkInspection,
    NeuronDetail,
    NeuronState,
    WeightedEdge,
    sample_real_neural_network,
)
from silverlang.ml.teaching import (
    NetworkCodeTranslation,
    translate_network_for_learning,
)
from silverlang.ml.tensor import Tensor, matmul, relu, softmax
from silverlang.ml.tiny_gpt import TinyGPT

__all__ = [
    "LayerState",
    "LargeModelProfile",
    "MLPrincipleExample",
    "NeuralNetworkInspection",
    "NeuronDetail",
    "NeuronState",
    "NetworkCodeTranslation",
    "Tensor",
    "TinyGPT",
    "WeightedEdge",
    "core_ml_principles",
    "matmul",
    "one_terabyte_parameter_memory_profile",
    "one_trillion_parameter_profile",
    "relu",
    "sample_real_neural_network",
    "softmax",
    "translate_network_for_learning",
]
