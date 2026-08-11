# Splitting The Silver Family

The root repository is the integration workspace. The four Python packages can
become independent repositories without sharing runtime dependencies.

## Package boundaries

| Repository | Source directory | Distribution |
| --- | --- | --- |
| `silver-data` | `packages/data` | `silver-data` |
| `silver-run` | `packages/run` | `silver-run` |
| `silver-diagnostics` | `packages/diagnostics` | `silver-diagnostics` |
| `silver-adapters` | `packages/adapters` | `silver-adapters` |

`silver-lang` is the root Python/PyPI distribution. The four companion
distributions remain under `packages/` until they are extracted.

## Before extraction

From the root checkout:

```bash
python3 -m pip install -e 'packages/data[dev,pandas]' \
  -e 'packages/run[dev]' \
  -e 'packages/diagnostics[dev]' \
  -e 'packages/adapters[dev,remote]'
python3 -m pytest tests packages/data/tests packages/run/tests packages/diagnostics/tests packages/adapters/tests
```

Do not extract `dist/`, `node_modules/`, `__pycache__/`, `.pytest_cache/`,
`.hypothesis/`, `build/`, or `*.egg-info/`. They are generated files and are
already ignored by the root repository.

## Extraction procedure

For each package, create a new empty repository and copy only its package
directory contents to that repository's root. Preserve:

- `src/`
- `tests/`
- `README.md`
- `LICENSE`
- `CHANGELOG.md`
- `CONTRIBUTING.md`
- `SECURITY.md`
- `MANIFEST.in`
- `pyproject.toml`
- package-specific `.github/` files

Then update the package's `project.urls` to its new repository URL and run:

```bash
python3 -m pip install -e '.[dev]'
pytest
python3 -m build
python3 -m twine check dist/*
```

Install the resulting wheel in a clean environment before publishing it.

## Publishing boundary

Repository creation, organization transfer, GitHub pushes, PyPI publication,
maintainer assignment, and release-token configuration are external actions.
They must be reviewed and performed by an authorized maintainer. This workspace
does not run those actions automatically.

## Why this structure helps users

- Beginners install one small package instead of a monorepo dependency bundle.
- PyTorch users can keep their existing environment and add only adapters.
- Researchers can pin data, run, diagnostics, and adapter releases separately.
- Each repository can publish focused documentation and examples.