# Silver Ecosystem

Silver is being organized as a family of small open-source repositories rather
than one package that tries to own every ML backend.

## Repository Map

| Distribution          | Import package             | Responsibility                                                                  |
| --------------------- | -------------------------- | ------------------------------------------------------------------------------- |
| `silver-lang`         | `silverlang`               | Language/runtime plus the complete visual experiment report                     |
| `silver-data`         | `silver_data`              | Dataset contracts, drift, splits, and neural-input flow                         |
| `silver-run`          | `silver_run`               | Durable lifecycle, event journals, checkpoints, and run timelines               |
| `silver-diagnostics`  | `silver_diagnostics`       | Training-health curves and per-layer activation/gradient diagnosis              |
| `silver-torch`        | `silver_torch`             | PyTorch preprocessing, training, and observed layer inspection                  |
| `silver-adapters`     | `silver_adapters`          | Portable topology across PyTorch-like, Keras-like, and serialized models        |

The packages are related by contracts, not by a requirement that users install
everything. A user can use `silver-data` alone. A researcher can use
`silver-run` around a custom training loop. A beginner can start with
`silver-lang` and add the other layers later.

## Why Separate Repositories

- Users can install only the layer they need.
- Backend integrations do not force Python or native ML dependencies on everyone.
- Each package can have its own release cadence and maintainers.
- Smaller repositories are easier to understand and contribute to.
- The organization can offer one coherent ecosystem without creating one giant
  framework.

## Current Status

All six distributions have independent repositories, CI, trusted publishing,
versioned public APIs, changelogs, and installable PyPI artifacts. The
`silver-lang[ecosystem]` extra pins compatible stable releases while every
companion remains independently useful.

The 1.1 visual contracts compose without a server: data explains tensor inputs,
adapters normalize topology, PyTorch measures live layers, diagnostics evaluates
signals, run storage replays the lifecycle, and Silver assembles the standalone
HTML dashboard. See [Neural visual inspection](neural-visual-inspection.md).
