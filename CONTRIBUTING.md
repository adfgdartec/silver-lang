# Contributing To Silver

Thank you for taking a look. Silver is intentionally small: the best
contributions make one behavior clearer, more useful, or more testable without
making the reference implementation harder to understand.

The central idea is inspectability. A contribution should preserve as much of
the following as the feature allows:

- source behavior can be followed through syntax, IR, bytecode, VM, or traces;
- agent workflows can be replayed and checked;
- ML operations expose their data and gradients in the reference path;
- public Python contracts say what callers can rely on;
- tests demonstrate behavior rather than only checking object shape.

## Before You Start

Silver targets Python 3.9 or newer. Install the root development package and
the companion package test dependencies with pip.

## Local Development

```bash
python3 -m pip install -e '.[dev]' \
  -e 'packages/data[dev,pandas]' \
  -e 'packages/run[dev]' \
  -e 'packages/diagnostics[dev]' \
  -e 'packages/adapters[dev,remote]'
python3 -m pytest tests packages/data/tests packages/run/tests packages/diagnostics/tests packages/adapters/tests
python3 -m build
```

## Pull Request Bar

- Add or update tests for language, runtime, compiler, agent, or ML changes.
- Add docs for new syntax, agent semantics, public APIs, or ML behavior.
- Do not introduce parser generators or hidden ML dependencies in the reference
  path.
- Keep deterministic traces stable unless the change intentionally updates the
  trace schema.
- Keep documentation honest about whether a feature executes today or is an
  inspectable design contract.
- Keep the change focused and explain its user-facing reason in the pull request.

## How We Code Here

- Keep low-level paths explicit.
- Add convenience only when it teaches or removes real friction.
- Write names a human would say out loud: `compileSilverMl`, `explain`, and
  `stableDigest`.
- Let tests describe the promise.
- Prefer a small implementation over a general abstraction introduced for one
  caller.

## Good First Contributions

- Add a regression test for an edge case in the language or VM.
- Improve an example so a new user can run it without knowing the internals.
- Add an executable ML operation with forward, gradient, serialization, and
  inspection tests.
- Turn one architecture blueprint into a small, deterministic executable model.
- Improve error messages while preserving stable behavior where callers depend
  on it.

Please open an issue first for a broad architectural change. That gives the
design a chance to settle before implementation begins.
