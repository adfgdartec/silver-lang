# Silver Ecosystem

Silver is being organized as a family of small open-source repositories rather
than one package that tries to own every ML backend.

## Repository Map

| Distribution          | Import package             | Responsibility                                                                  |
| --------------------- | -------------------------- | ------------------------------------------------------------------------------- |
| `silver-lang`         | `silverlang`               | Silver language, compiler, VM, native reference ML, and CLI                     |
| `silver-data`         | `silver_data`              | Dataset contracts, loaders, schema reports, validation, splits, fingerprints    |
| `silver-run`          | `silver_run`               | Training lifecycle, backend event streams, pause/resume/stop, checkpoints       |
| `silver-diagnostics`  | `silver_diagnostics`       | Framework-neutral data and training failure diagnosis                           |
| `silver-adapters`     | `silver_adapters`          | Optional PyTorch, Keras, TensorFlow, notebook, data, and remote-backend bridges |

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

The five Python distributions are prepared locally: the core distribution is
at the repository root, and the four companion distributions are under
`packages/`. They are built with `python3 build_packages.py`. They are not
published and no GitHub repositories have been created by this workspace.

The adapters package now defines executable process descriptors and JSONL
protocol tooling for external frameworks. It remains optional and does not
import PyTorch, Keras, or TensorFlow into the core packages.

## Moving A Package Into Its Repository

For each package directory:

1. Copy the directory into its own repository.
2. Move its README, license, `pyproject.toml`, source, and tests to the root.
3. Set the repository URL and issue URL in `pyproject.toml`.
4. Add CI that installs the package's `dev` extras and runs `pytest` plus a wheel build.
5. Publish only after a real consumer installs its wheel successfully.

Creating organization repositories, assigning maintainers, publishing the
Python distributions to PyPI, and configuring CI are external actions that must
be performed by an authorized maintainer.
