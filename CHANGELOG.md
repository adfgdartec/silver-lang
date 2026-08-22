# Changelog

All notable Silver changes should be recorded here.

## 0.4.0 - 2026-08-22

- Cleaned compiler and generated teaching-code paths for strict lint validation.
- Expanded CI across every supported Python release.
- Added tag/version verification and artifact inspection before trusted publishing.

## 0.3.0 - 2026-08-15

- Added the supervised-learning cookbook and coordinated release instructions.

## 0.2.0 - 2026-08-15

- Added stdin support to the `silver` CLI (`silver run -`) for shell pipelines.
- Added single-quoted string literals to the language lexer.
- Added queryable trace counts and event-kind filtering for runtime inspection.
- Added Silver model plans that translate native model definitions into runtime-neutral transformer specs.
- Promoted the package release path to a reproducible, OIDC-based PyPI workflow.

## 0.1.0

- Added the native `silver-lang` npm package for Node.js 18 and newer.
- Added TypeScript declarations, ESM exports, and the `silver` CLI.
- Added native language execution, deterministic traces, compiler, bytecode,
  stack VM, runtime memory utilities, graph models, package management, agent
  workflows, application planning, module loading, and IDE models.
- Added native ML layers, classifiers, tensor inspection, autodiff, and ML source
  compilation.
- Added computed neural-network inspection, Silver/Python teaching translation,
  deterministic TinyGPT generation, virtual large-model profiles, and typed
  blueprints for Transformer and deep-learning model families.
- Documented the executable reference path separately from architecture
  blueprints and added a clearer contributor and local tarball workflow.
- Added local tarball testing instructions so consumers can validate a release
  before registry publication.
