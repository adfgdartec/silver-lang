# Choose Your Silver Path

Silver has six independent PyPI distributions: `silver-lang`, `silver-data`,
`silver-run`, `silver-diagnostics`, `silver-adapters`, and `silver-torch`. Install only the
layer your project needs.

## Learning programming and ML

```bash
python -m pip install silver-lang
```

Use the core package for small Silver programs, compiler and VM experiments,
tensors, autodiff, dense networks, TinyGPT, and inspectable model graphs.

## Preparing datasets

```bash
python -m pip install silver-data
```

The base package handles records, JSON, JSONL, CSV, validation, fingerprints,
and reproducible splits without pandas. Add pandas only for DataFrame input and
output:

```bash
python -m pip install 'silver-data[pandas]'
```

## Using PyTorch, TensorFlow, or Keras

Keep your model in the framework you already use. Add Silver around it:

```bash
python -m pip install silver-run silver-diagnostics silver-adapters
python -m pip install 'silver-adapters[pytorch]'
python -m pip install 'silver-torch[pytorch]'
```

Your training loop remains yours. Emit JSONL events, record lifecycle state,
save checkpoints, and run inexpensive diagnostics before spending GPU time.

## Researching an algorithm from scratch

Use `silver-lang` for small executable reference implementations and inspectable
tensor/autodiff experiments. Combine it with `silver-data` for reproducible
inputs, `silver-diagnostics` for invariants, and `silver-run` for experiment
lifecycle and checkpoint contracts.

## Notebooks and remote jobs

Install only the relevant adapter extras:

```bash
python -m pip install 'silver-adapters[jupyter]'
python -m pip install 'silver-adapters[remote]'
```

Adapters describe commands, requests, notebook cells, and event protocols. They
do not silently install frameworks or hide network calls.

## What Silver is not

Silver is not a replacement for PyTorch, JAX, TensorFlow, a data lake, or a
cluster scheduler. It is an inspectability, reproducibility, diagnostics, and
interoperability layer that lets those tools remain in place.
