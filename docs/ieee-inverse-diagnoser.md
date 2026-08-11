# IEEEInverseDiagnoser: Python package guide

Silver is split into small packages so a research project can choose its
dependencies:

| Package | Use |
| --- | --- |
| `silver-lang` | Run Silver programs and inspect traces and ML structure. |
| `silver-data` | Load, validate, fingerprint, and split CSV/JSON/JSONL/pandas data. |
| `silver-diagnostics` | Detect empty data, shape mismatches, non-finite values, and unstable metrics. |
| `silver-run` | Track run state, events, pauses, failures, and checkpoints. |
| `silver-adapters` | PyTorch checkpoints, import plans, JSONL events, notebooks, and remote bridges. |
| `silver-torch` | Fit preprocessing on train data and create optimized PyTorch tensors/loaders. |

Install the research stack with:

```bash
pip install silver-lang silver-data silver-diagnostics silver-run
pip install 'silver-adapters[pytorch]' 'silver-torch[pytorch]'
```

The split API returns a `DatasetSplit` object, so use
`splits.train`, `splits.validation`, and `splits.test` rather than tuple
unpacking.

Use `silver_data.Dataset` as the reproducibility boundary, diagnose before
fitting, fit `silver_torch` only on training rows, and wrap training with
`silver_run.TrainingRun`. `silver_adapters.PyTorchBridge` persists checkpoints;
it is not the preprocessing layer.

The new layer is opt-in and lazy-imports PyTorch, so the core data and
diagnostics packages remain usable without CUDA. Its optimizations are
hardware- and architecture-dependent; benchmark the compiled loader against a
baseline instead of assuming a universal multiplier.

For research correctness, fit exactly once on the training split. The fitted
pipeline owns numeric statistics, categorical vocabularies, a training
fingerprint, and a deterministic label mapping. Validation and test rows pass
through `transform()` or `dataloader()` without changing those values. Use
`benchmark()` to record samples/second for each architecture and loader
configuration in the experiment metadata.
