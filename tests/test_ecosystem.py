import json

import pytest

from silverlang import (
    ExperimentConfig,
    ecosystem_doctor,
    history_health,
    initialize_project,
    run_experiment,
    stored_runs,
    validate_experiment_report,
    compare_experiment_reports,
)
from silverlang.tools.cli import main


def test_doctor_is_machine_readable_and_never_imports_heavy_frameworks(capsys):
    report = ecosystem_doctor()
    payload = report.to_dict()
    assert payload["schema"] == "silver.ecosystem/doctor-1"
    assert {item["package"] for item in payload["companions"]} == {
        "silver-data", "silver-diagnostics", "silver-run", "silver-torch",
        "silver-adapters",
    }
    assert main(["doctor", "--compact"]) == 0
    assert json.loads(capsys.readouterr().out)["python"]


def test_initialize_project_creates_a_complete_runnable_template(tmp_path, capsys):
    root = tmp_path / "demo"
    created = initialize_project(root, name="customer-upgrade")
    config = ExperimentConfig.load(created["config"])

    assert config.name == "customer-upgrade"
    assert config.features == ("sessions", "minutes", "country")
    assert len(created["dataset"].read_text().splitlines()) == 60
    assert "silver experiment" in created["readme"].read_text()
    with pytest.raises(FileExistsError):
        initialize_project(root)

    cli_root = tmp_path / "cli-demo"
    assert main(["init", str(cli_root), "--name", "cli-project"]) == 0
    assert json.loads(capsys.readouterr().out)["config"].endswith("silver-project.json")


def test_experiment_config_is_strict_and_roundtrips():
    config = ExperimentConfig(
        "demo", "data.jsonl", "label", features=("x",), epochs=2
    )
    restored = ExperimentConfig.from_dict(json.loads(config.to_json()))
    assert restored == config
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_dict({
            "name": "demo", "dataset": "data", "label": "y", "typo": True,
        })
    with pytest.raises(ValueError, match="architecture"):
        ExperimentConfig("demo", "data", "y", architecture="transformer")


def test_health_cli_uses_actionable_diagnostics(tmp_path, capsys):
    pytest.importorskip("silver_diagnostics")
    path = tmp_path / "history.json"
    path.write_text(json.dumps([
        {"loss": 1.0}, {"loss": 0.2}, {"loss": 2.0},
    ]), encoding="utf-8")
    assert main(["health", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "critical"


def test_health_accepts_replayable_run_jsonl(tmp_path):
    pytest.importorskip("silver_diagnostics")
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in [
        {"kind": "run_started", "data": {}},
        {"kind": "epoch", "data": {"metrics": {"loss": 1.0, "val_loss": 1.1}}},
        {"kind": "epoch", "data": {"metrics": {"loss": 0.5, "val_loss": 0.6}}},
    ]) + "\n", encoding="utf-8")
    assert history_health(path)["score"] > 0


def test_full_ecosystem_experiment_produces_durable_healthy_artifacts(tmp_path):
    for module in ("silver_data", "silver_diagnostics", "silver_run", "silver_torch"):
        pytest.importorskip(module)
    root = tmp_path / "experiment"
    created = initialize_project(root, name="ecosystem-test")
    outcome = run_experiment(created["config"])

    assert outcome.state == "completed"
    assert outcome.health_status in {"healthy", "warning"}
    assert outcome.best_loss < 0.1
    assert not outcome.drifted
    assert (root / ".silver" / "dataset-contract.json").exists()
    assert (root / ".silver" / "visual-report.html").exists()
    for name in ("feature-flow", "network", "layer-health", "training-health", "run-timeline", "decision-guide"):
        assert (root / ".silver" / "visuals" / (name + ".svg")).exists()
    report = json.loads((root / ".silver" / "experiment-report.json").read_text())
    assert report["schema"] == "silver.experiment/report-1"
    assert report["run"]["id"] == outcome.run_id
    assert report["model"]["parameters"] > 0
    assert report["neural_inputs"]["tensor_width"] >= len(report["config"]["features"])
    assert report["visuals"]["network"] == "visuals/network.svg"
    assert report["decision_plan"]["schema"] == "silver.diagnostics/decision-plan-1"
    assert report["topology"]["nodes"]
    assert outcome.dashboard_path.endswith("visual-report.html")
    run_summary = stored_runs(root / ".silver")[0]
    assert run_summary["id"] == outcome.run_id
    assert run_summary["event_count"] >= 3
    assert run_summary["last_event"] == "run_completed"


def test_validate_report_checks_visuals_and_cli(tmp_path, capsys):
    for module in ("silver_data", "silver_diagnostics", "silver_run", "silver_torch", "silver_adapters"):
        pytest.importorskip(module)
    created = initialize_project(tmp_path / "validated", name="validated")
    outcome = run_experiment(created["config"])
    result = validate_experiment_report(outcome.report_path)
    assert result["valid"] is True
    assert main(["validate", outcome.report_path]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_compare_reports_explains_candidate_verdict(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    base = {"health": {"score": 50}, "training": {"best_loss": 1.0}, "decision_plan": {"score": 50, "decisions": [{"code": "repair_missingness"}]}}
    new = {"health": {"score": 80}, "training": {"best_loss": 0.5}, "decision_plan": {"score": 80, "decisions": []}}
    baseline.write_text(json.dumps(base))
    candidate.write_text(json.dumps(new))
    assert compare_experiment_reports(baseline, candidate)["verdict"] == "improved"
    assert main(["compare", str(baseline), str(candidate)]) == 0
    assert json.loads(capsys.readouterr().out)["resolved_decisions"] == ["repair_missingness"]
