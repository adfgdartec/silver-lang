"""Flagship Silver ecosystem workflows with optional companion packages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
import json
from pathlib import Path
import platform
import re
from typing import Any, Mapping


COMPANIONS = (
    ("silver-data", "silver_data", "Dataset contracts, drift, and neural-input visuals"),
    ("silver-diagnostics", "silver_diagnostics", "Visual model and training health"),
    ("silver-run", "silver_run", "Durable runs, checkpoints, and visual timelines"),
    ("silver-torch", "silver_torch", "Training plus activation and gradient inspection"),
    ("silver-adapters", "silver_adapters", "Portable framework topology and bridges"),
)


@dataclass(frozen=True, slots=True)
class PackageStatus:
    package: str
    module: str
    purpose: str
    installed: bool
    version: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DoctorReport:
    python: str
    platform: str
    silver_lang: str
    companions: tuple[PackageStatus, ...]

    @property
    def ready_for_experiments(self) -> bool:
        required = {"silver-data", "silver-diagnostics", "silver-run", "silver-torch"}
        return all(item.installed for item in self.companions if item.package in required)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.ecosystem/doctor-1",
            "python": self.python,
            "platform": self.platform,
            "silver_lang": self.silver_lang,
            "ready_for_experiments": self.ready_for_experiments,
            "companions": [item.to_dict() for item in self.companions],
        }


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    dataset: str
    label: str
    features: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    task: str = "classification"
    architecture: str = "mlp"
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 0.01
    seed: int = 17
    output: str = ".silver"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.name):
            raise ValueError("experiment name must be a safe, non-empty identifier")
        if not self.dataset or not self.label:
            raise ValueError("dataset and label are required")
        if self.task not in ("classification", "regression"):
            raise ValueError("task must be classification or regression")
        if self.architecture != "mlp":
            raise ValueError("the Silver experiment runner currently supports architecture 'mlp'")
        if self.batch_size < 1 or self.epochs < 1 or self.learning_rate <= 0 or self.seed < 0:
            raise ValueError("batch size, epochs, and learning rate must be positive")
        if len(set(self.features)) != len(self.features):
            raise ValueError("features must not contain duplicates")
        if set(self.categorical) - set(self.features) and self.features:
            raise ValueError("categorical columns must be listed as features")

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["schema"] = "silver.experiment/config-1"
        value["features"] = list(self.features)
        value["categorical"] = list(self.categorical)
        return value

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExperimentConfig":
        schema = value.get("schema", "silver.experiment/config-1")
        if schema != "silver.experiment/config-1":
            raise ValueError("unsupported experiment config schema")
        allowed = {
            "schema", "name", "dataset", "label", "features", "categorical",
            "task", "architecture", "batch_size", "epochs", "learning_rate",
            "seed", "output",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("unknown experiment fields: %s" % ", ".join(unknown))
        return cls(
            name=str(value.get("name", "silver-demo")),
            dataset=str(value.get("dataset", "")),
            label=str(value.get("label", "")),
            features=tuple(value.get("features", ())),
            categorical=tuple(value.get("categorical", ())),
            task=str(value.get("task", "classification")),
            architecture=str(value.get("architecture", "mlp")),
            batch_size=int(value.get("batch_size", 32)),
            epochs=int(value.get("epochs", 30)),
            learning_rate=float(value.get("learning_rate", 0.01)),
            seed=int(value.get("seed", 17)),
            output=str(value.get("output", ".silver")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("experiment config must be a JSON object")
        return cls.from_dict(value)


@dataclass(frozen=True, slots=True)
class ExperimentOutcome:
    run_id: str
    state: str
    dataset_fingerprint: str
    contract_path: str
    checkpoint_path: str
    report_path: str
    dashboard_path: str
    best_epoch: int
    best_loss: float
    health_status: str
    health_score: int
    drifted: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.experiment/outcome-1",
            **asdict(self),
        }


def ecosystem_doctor() -> DoctorReport:
    companions = []
    for package, module, purpose in COMPANIONS:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = None
        companions.append(PackageStatus(package, module, purpose, version is not None, version))
    try:
        silver_version = metadata.version("silver-lang")
    except metadata.PackageNotFoundError:
        from silverlang import __version__ as silver_version
    return DoctorReport(
        python=platform.python_version(),
        platform=platform.platform(),
        silver_lang=silver_version,
        companions=tuple(companions),
    )


def initialize_project(directory: str | Path, *, name: str = "silver-demo", force: bool = False) -> dict[str, Path]:
    """Create a runnable tabular-classification project with useful sample data."""
    root = Path(directory)
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError("project directory is not empty; pass force=True to overwrite templates")
    data_directory = root / "data"
    data_directory.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig(
        name=name,
        dataset="data/train.jsonl",
        label="upgraded",
        features=("sessions", "minutes", "country"),
        categorical=("country",),
        epochs=25,
    )
    config_path = root / "silver-project.json"
    config_path.write_text(config.to_json() + "\n", encoding="utf-8")
    rows = []
    countries = ("US", "CA", "GB", "DE")
    for index in range(60):
        sessions = index % 12 + 1
        minutes = sessions * 6 + (index % 5)
        upgraded = int(minutes >= 42 or sessions >= 9)
        rows.append({
            "sessions": sessions,
            "minutes": minutes,
            "country": countries[index % len(countries)],
            "upgraded": upgraded,
        })
    dataset_path = data_directory / "train.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    readme_path = root / "README.md"
    readme_path.write_text(
        "# %s\n\nRun the complete local experiment:\n\n"
        "```bash\npython -m pip install 'silver-lang[ecosystem]'\n"
        "silver experiment silver-project.json\n```\n" % name,
        encoding="utf-8",
    )
    return {"config": config_path, "dataset": dataset_path, "readme": readme_path}


def run_experiment(config_path: str | Path, *, output: str | Path | None = None) -> ExperimentOutcome:
    """Run dataset → contract → tensors → training → health → durable artifacts."""
    try:
        from silver_data import Dataset
        from silver_diagnostics import (
            build_debug_plan, diagnose_layer_health, diagnose_training_health,
        )
        from silver_run import LocalRunStore, TrainingRun, TrainingRunOptions
        from silver_torch import (
            SilverPreprocessSpec,
            SilverTorchPipeline,
            SilverTrainer,
            TrainingConfig,
            build_tabular_model,
            inspect_model,
        )
        from silver_adapters import adapt_model_topology
    except ImportError as error:
        raise RuntimeError(
            "the experiment runner requires silver-lang[ecosystem]"
        ) from error

    config_file = Path(config_path).resolve()
    config = ExperimentConfig.load(config_file)
    dataset_path = (config_file.parent / config.dataset).resolve()
    dataset = Dataset.from_path(config.name, str(dataset_path))
    rows = dataset.records()
    if len(rows) < 10:
        raise ValueError("experiments require at least 10 rows for train/validation splits")
    features = config.features or tuple(
        name for name in dataset.columns() if name != config.label
    )
    if not features or config.label in features:
        raise ValueError("features must be non-empty and exclude the label")
    categorical = config.categorical
    if set(categorical) - set(features):
        raise ValueError("categorical columns must be included in features")
    split = dataset.split(
        0.8, 0.2, 0.0,
        shuffle=True,
        seed=config.seed,
        stratify=config.label if config.task == "classification" else None,
    )
    pipeline = SilverTorchPipeline(SilverPreprocessSpec(
        name=config.name,
        features=tuple(features),
        categorical=tuple(categorical),
        label=config.label,
        architecture="mlp",
        missing="mean",
        label_type=config.task,
        batch_size=config.batch_size,
        seed=config.seed,
    )).fit(split.train.records())
    train_loader = pipeline.dataloader(split.train.records())
    validation_loader = pipeline.dataloader(split.validation.records())
    output_size = len(pipeline.label_mapping) if config.task == "classification" else 1
    if config.task == "classification" and output_size < 2:
        raise ValueError("classification requires at least two labels in the training split")
    model = build_tabular_model(len(features), output_size)
    output_root = Path(output) if output is not None else config_file.parent / config.output
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_store = LocalRunStore(str(output_root / "runs"))
    run = TrainingRun(TrainingRunOptions(
        metadata={
            "experiment": config.name,
            "dataset": dataset.fingerprint(),
            "features": list(features),
            "task": config.task,
        },
        run_store=run_store,
    ))
    checkpoint_path = output_root / "checkpoints" / (run.id + ".pt")
    trainer = SilverTrainer(model, TrainingConfig(
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        task=config.task,
        seed=config.seed,
        checkpoint_path=str(checkpoint_path),
    ))

    def record_epoch(event: Mapping[str, Any]) -> None:
        run.emit(str(event["kind"]), {
            key: value for key, value in event.items() if key != "kind"
        })

    run.start()
    try:
        training = trainer.fit(
            train_loader, validation_loader, on_epoch=record_epoch
        )
        run.complete()
    except Exception as error:
        run.fail(error)
        raise
    health = diagnose_training_health(training.metric_history(), patience=min(5, max(2, len(training.history))))
    contract = dataset.contract()
    drift = split.train.compare(split.validation, threshold=0.3)
    input_profile = split.train.neural_input_profile(
        features=list(features), categorical=list(categorical), label=config.label,
    )
    example_batch = next(iter(validation_loader))
    example_features = example_batch[0] if isinstance(example_batch, (tuple, list)) else example_batch
    inspection = inspect_model(model, example_features)
    layer_health = diagnose_layer_health([layer.to_dict() for layer in inspection.layers])
    topology = adapt_model_topology(model)
    decision_plan = build_debug_plan(
        training=health.to_dict(),
        layers=[layer.to_dict() for layer in inspection.layers],
        neural_inputs=input_profile.to_dict(),
        topology=topology.to_dict(),
    )
    stored_run = run_store.load(run.id)
    contract_path = output_root / "dataset-contract.json"
    contract_path.write_text(contract.to_json() + "\n", encoding="utf-8")
    visual_directory = output_root / "visuals"
    visual_directory.mkdir(parents=True, exist_ok=True)
    visual_paths = {
        "feature_flow": visual_directory / "feature-flow.svg",
        "network": visual_directory / "network.svg",
        "layer_health": visual_directory / "layer-health.svg",
        "training_health": visual_directory / "training-health.svg",
        "run_timeline": visual_directory / "run-timeline.svg",
        "decision_guide": visual_directory / "decision-guide.svg",
    }
    visual_paths["feature_flow"].write_text(input_profile.to_svg() + "\n", encoding="utf-8")
    visual_paths["network"].write_text(
        inspection.to_svg(title=config.name + " network") + "\n", encoding="utf-8"
    )
    visual_paths["layer_health"].write_text(layer_health.to_svg() + "\n", encoding="utf-8")
    visual_paths["training_health"].write_text(
        health.to_svg(training.metric_history()) + "\n", encoding="utf-8"
    )
    visual_paths["run_timeline"].write_text(stored_run.to_svg() + "\n", encoding="utf-8")
    visual_paths["decision_guide"].write_text(decision_plan.to_svg() + "\n", encoding="utf-8")
    report_path = output_root / "experiment-report.json"
    report_path.write_text(json.dumps({
        "schema": "silver.experiment/report-1",
        "config": config.to_dict(),
        "run": run.summary(),
        "training": training.to_dict(),
        "health": health.to_dict(),
        "layer_health": layer_health.to_dict(),
        "model": inspection.to_dict(),
        "topology": topology.to_dict(),
        "neural_inputs": input_profile.to_dict(),
        "decision_plan": decision_plan.to_dict(),
        "drift": drift.to_dict(),
        "visuals": {
            name: str(path.relative_to(output_root)) for name, path in visual_paths.items()
        },
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    from .reporting import render_experiment_dashboard

    dashboard_path = render_experiment_dashboard(report_path)
    return ExperimentOutcome(
        run_id=run.id,
        state=run.state.value,
        dataset_fingerprint=dataset.fingerprint(),
        contract_path=str(contract_path),
        checkpoint_path=str(checkpoint_path),
        report_path=str(report_path),
        dashboard_path=str(dashboard_path),
        best_epoch=training.best_epoch,
        best_loss=training.best_loss,
        health_status=health.status,
        health_score=health.score,
        drifted=drift.drifted,
    )


def history_health(path: str | Path) -> dict[str, object]:
    try:
        from silver_diagnostics import diagnose_training_health
    except ImportError as error:
        raise RuntimeError("history analysis requires silver-diagnostics") from error
    source = Path(path).read_text(encoding="utf-8")
    try:
        value = json.loads(source)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in source.splitlines() if line.strip()]
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("metric history must be a JSON array of objects")
    history = []
    for item in value:
        data = item.get("data")
        metrics = data.get("metrics") if isinstance(data, dict) else None
        if isinstance(metrics, dict):
            history.append(metrics)
        elif "loss" in item or "val_loss" in item:
            history.append(item)
    if not history:
        raise ValueError("metric history does not contain loss or validation metrics")
    return diagnose_training_health(history).to_dict()


def validate_experiment_report(path: str | Path, *, strict: bool = False) -> dict[str, object]:
    """Validate a generated report and all referenced visual artifacts."""
    report_path = Path(path).resolve()
    issues: list[str] = []
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"schema": "silver.experiment/validation-1", "valid": False,
                "report": str(report_path), "issues": [str(error)], "visuals": {}}
    if not isinstance(report, dict):
        issues.append("report root must be an object")
        report = {}
    if report.get("schema") != "silver.experiment/report-1":
        issues.append("unsupported or missing report schema")
    plan = report.get("decision_plan")
    if not isinstance(plan, dict) or plan.get("schema") != "silver.diagnostics/decision-plan-1":
        issues.append("decision_plan is missing or has an unsupported schema")
    visuals = report.get("visuals")
    checked: dict[str, bool] = {}
    if not isinstance(visuals, dict) or not visuals:
        issues.append("report has no visual artifacts")
    else:
        for name, relative in visuals.items():
            candidate = (report_path.parent / str(relative)).resolve()
            safe = candidate.is_relative_to(report_path.parent)
            exists = safe and candidate.is_file() and candidate.stat().st_size > 32
            checked[str(name)] = bool(exists)
            if not safe:
                issues.append("visual %s escapes the report directory" % name)
            elif not exists:
                issues.append("visual %s is missing or empty" % name)
    if strict and isinstance(plan, dict) and plan.get("status") == "critical":
        issues.append("decision plan is critical")
    return {"schema": "silver.experiment/validation-1", "valid": not issues,
            "report": str(report_path), "issues": issues, "visuals": checked,
            "decision_count": len(plan.get("decisions", ())) if isinstance(plan, dict) else 0}


def compare_experiment_reports(baseline: str | Path, candidate: str | Path) -> dict[str, object]:
    """Compare two reports without importing a training framework."""
    try:
        from silver_diagnostics import compare_reports
    except ImportError as error:
        raise RuntimeError("report comparison requires silver-diagnostics") from error
    left = json.loads(Path(baseline).read_text(encoding="utf-8"))
    right = json.loads(Path(candidate).read_text(encoding="utf-8"))
    return compare_reports(left, right).to_dict()


def stored_runs(directory: str | Path) -> tuple[dict[str, object], ...]:
    try:
        from silver_run import LocalRunStore
    except ImportError as error:
        raise RuntimeError("run inspection requires silver-run") from error
    root = Path(directory)
    runs_directory = root / "runs" if (root / "runs").is_dir() else root
    return tuple({
        "schema": "silver.run/summary-1",
        "id": run.id,
        "state": run.state,
        "metadata": dict(run.metadata),
        "duration": run.duration,
        "event_count": len(run.events),
        "last_event": run.events[-1].kind if run.events else None,
    } for run in LocalRunStore(str(runs_directory)).list_runs())
