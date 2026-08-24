# Changelog

## 1.5.1 - 2026-08-24

- Corrected sdist pruning to exclude build artifacts and repository metadata.

## 1.5.0 - 2026-08-24

- Removed internal repository-export/publishing instructions from the public README.
- Added maintainer-only release notes and PyPI-safe documentation links.

## 1.4.0 - 2026-08-23

- Added interactive Mission Control decision cards to the standalone dashboard.
- Added `silver compare BASELINE CANDIDATE` for evidence-backed experiment decisions.

## 1.3.0 - 2026-08-23

- Added `silver validate REPORT` to verify report schema, visual completeness, and safe artifact paths in CI or deployment checks.

## 1.2.0 - 2026-08-23

- Added a sixth decision-guide visual and `silver decisions REPORT` for evidence-backed debugging guidance.
- Ecosystem validation is rerun on main after companion wheels become available on PyPI.

All notable Silver changes should be recorded here.

## 1.1.0 - 2026-08-22

- Made every `silver experiment` generate five evidence-backed SVGs: feature
  flow, network layers, layer health, training health, and run timeline.
- Added a standalone visual experiment dashboard with actual topology,
  activations, gradients, tensor transformations, metrics, findings, and run state.
- Added `silver report` to rebuild or relocate the dashboard from a saved JSON report.
- Coordinated the stable visual-inspection contracts across all six Silver ML packages.

## 1.0.0 - 2026-08-22

- Added the flagship `silver init` → `silver experiment` workflow: a real,
  local-first path from dataset contracts and stratified splits through PyTorch
  training, durable run tracking, drift analysis, health scoring, checkpoints,
  and machine-readable reports.
- Added `silver doctor`, `silver health`, and `silver runs` for environment,
  training, and experiment inspection.
- Added strict JSON experiment contracts, runnable project generation, typed
  ecosystem APIs, and a clean-install end-to-end integration workflow.
- Added the `ecosystem` extra for installing the complete Silver package family.
- Declared the compiler, runtime, workbench, and ecosystem APIs stable for 1.0.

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
