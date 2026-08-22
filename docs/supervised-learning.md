# Silver supervised-learning cookbook

This guide shows the complete path from dataset requirements to a model,
diagnostics, visualizations, resource allocation, and a runnable adapter.

## 1. Describe the dataset contract

```python
from silver_data import Dataset

dataset = Dataset.from_records("faults", [
    {"tokens": [1, 4, 9], "label": "warning"},
    {"tokens": [2, 5, 8], "label": "healthy"},
])
profile = dataset.inspect()
split = dataset.split(train=0.8, validation=0.1, test=0.1, shuffle=True, seed=17)
```

The important under-the-hood rule is: fit preprocessing only on `split.train`,
then reuse that fitted state for validation and test data.

## 2. Check architecture requirements

```python
from silver_diagnostics import assess_supervised_system

assessment = assess_supervised_system("transformer", "classification", {
    "labels": True,
    "finite_features": True,
    "train_validation_test": True,
    "sequence_order": True,
    "scaled_numeric": True,
})
print(assessment.to_dict())
```

The registry covers linear models, trees, boosting, SVM, k-NN, Naive Bayes,
MLPs, CNNs, RNNs, transformers/GPT-style models, and GNNs. Add new families by
registering their principles and requirements in `silver_diagnostics.supervised`.

## 3. Build a transformer or GPT-style model

```python
import torch
from silver_torch import ModelBlueprint, build_model

blueprint = ModelBlueprint("fault-gpt", "transformer", {
    "vocab_size": 4096,
    "hidden_size": 256,
    "layers": 4,
    "heads": 8,
    "max_sequence_length": 512,
    "output_size": 3,
    "task": "classification",  # or "language_modeling"
})
model = build_model(blueprint)
logits = model(torch.randint(0, 4096, (8, 512)))
```

Language-modeling mode applies a causal attention mask. Classification and
regression modes pool the first sequence position before the output head.

## 4. Allocate GPU resources explicitly

```python
from silver_run import GPUDevice, GPUResourceScheduler, TaskResourceRequest

plan = GPUResourceScheduler([
    GPUDevice("0", memory_mb=24000), GPUDevice("1", memory_mb=24000),
]).plan([
    TaskResourceRequest("encoder", gpu_percent=70, memory_mb=14000, priority=10),
    TaskResourceRequest("evaluation", gpu_percent=25, memory_mb=4000),
])
allocation = plan.for_task("encoder")
process_env = allocation.environment()
```

The scheduler balances projected utilization, respects memory and preferred
GPU constraints, and reports rejected tasks. A launcher must apply the
environment contract or translate it into Slurm/Kubernetes/NVIDIA controls.

## 5. Use a framework adapter

```python
from silver_adapters import ModelSpec, PyTorchModelAdapter

adapter = PyTorchModelAdapter()
model = adapter.load(ModelSpec(
    name="fault-gpt", architecture="transformer", task="classification",
    config=blueprint.config,
), device="cuda:0")
```

For Hugging Face checkpoints, use `HuggingFaceModelAdapter` and install the
optional integration. It selects causal-LM loading for GPT-style tasks and
sequence-classification loading for classification tasks.

## 6. Analyze results and design visualizations

```python
from silver_diagnostics import analyze_confusion_matrix
from silver_data import design_visualization_plan

confusion = analyze_confusion_matrix(
    [[90, 8, 2], [5, 88, 7], [1, 6, 93]],
    labels=["healthy", "warning", "failure"],
)
print(confusion.macro_f1, confusion.top_confusions)

visuals = design_visualization_plan({"architecture": {
    "uses": ["data", "diagnostics", "run", "torch"],
    "signals": ["dataset", "labels", "predictions", "metrics", "history", "run", "events", "features", "pipeline"],
}})
print([item.key for item in visuals.selected])
```

The planner omits visualizations whose package or data signal is absent and
explains every omission in `visuals.omitted`.

## Local commands for every package

Run these from the umbrella checkout:

```bash
cd silver-lang && python -m pip install -e '.[dev]' && python -m pytest -q && python -m build
cd ../silver-data && python -m pip install -e '.[dev]' && python -m pytest -q && python -m build
cd ../silver-diagnostics && python -m pip install -e '.[dev]' && python -m pytest -q && python -m build
cd ../silver-run && python -m pip install -e '.[dev]' && python -m pytest -q && python -m build
cd ../silver-adapters && python -m pip install -e '.[dev]' && python -m pytest -q && python -m build
cd ../silver-torch && python -m pip install -e '.[dev,pytorch]' && python -m pytest -q && python -m build
```

## Release commands

Each package is an independent repository. After tests pass, run the matching
commands inside each package directory:

```bash
git add -A
git commit -m "Release 1.0.0"
git tag -a v1.0.0 -m "silver-<package> 1.0.0"
git push origin main --follow-tags
```

The tag triggers the package's OIDC PyPI workflow after the repository's `pypi`
environment and Trusted Publisher are configured.
