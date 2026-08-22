# Silver 1.0 quickstart

Silver is a local-first, inspectable machine-learning workflow. It does not
require an account, hosted service, or tracking server.

## Install the complete ecosystem

```bash
python -m pip install "silver-lang[ecosystem]"
silver doctor
```

`silver doctor` checks every companion package and reports its version and
capabilities. Add `--compact` when another tool will consume the JSON output.

## Create and run an experiment

```bash
silver init customer-upgrade --name customer-upgrade
cd customer-upgrade
silver experiment silver-project.json
```

The generated project includes a runnable dataset and a strict configuration:

```json
{
  "schema": "silver.experiment/config-1",
  "name": "customer-upgrade",
  "dataset": "data/train.jsonl",
  "label": "upgraded",
  "features": ["sessions", "minutes", "country"],
  "categorical": ["country"],
  "task": "classification",
  "architecture": "mlp",
  "batch_size": 32,
  "epochs": 25,
  "learning_rate": 0.01,
  "seed": 17,
  "output": ".silver"
}
```

Unknown fields fail fast instead of being silently ignored.

## Inspect the result

```text
.silver/
├── checkpoints/<run-id>.pt
├── dataset-contract.json
├── experiment-report.json
└── runs/<run-id>/
    ├── events.jsonl
    └── run.json
```

The report records the resolved configuration, data contract, drift signals,
training metrics, health diagnosis, recommendations, and artifact locations.
The event log is append-only and replayable.

```bash
silver runs .silver
silver health .silver/runs/<run-id>/events.jsonl
```

## Use the packages independently

- `silver-data` provides data contracts, deterministic splitting, and drift.
- `silver-torch` provides preprocessing and a production-oriented trainer.
- `silver-diagnostics` turns metric histories into actionable health reports.
- `silver-run` persists run state and replayable events locally.
- `silver-adapters` discovers integrations and executes JSONL bridges safely.
- `silver-lang` supplies the CLI and remains dependency-free at its core.
