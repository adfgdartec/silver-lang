import json

import pytest

from silverlang.reporting import render_experiment_dashboard
from silverlang.tools.cli import main


def test_report_renderer_embeds_visuals_and_summary(tmp_path):
    visual = tmp_path / "visuals" / "network.svg"
    visual.parent.mkdir()
    visual.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>Layer A</text></svg>')
    report = tmp_path / "experiment-report.json"
    report.write_text(json.dumps({
        "schema": "silver.experiment/report-1",
        "config": {"name": "legendary-network"},
        "run": {"id": "run-1", "state": "completed"},
        "training": {"best_epoch": 4, "best_loss": 0.1},
        "health": {"score": 96, "status": "healthy"},
        "model": {"parameters": 1234, "trainable_parameters": 1200},
        "visuals": {"network": "visuals/network.svg"},
    }))
    output = render_experiment_dashboard(report)
    html = output.read_text()
    assert "legendary-network" in html
    assert "Layer A" in html
    assert "1,234" in html
    assert "96/100" in html


def test_report_renderer_rejects_visual_path_escape(tmp_path):
    outside = tmp_path.parent / "outside.svg"
    outside.write_text("<svg/>")
    report = tmp_path / "experiment-report.json"
    report.write_text(json.dumps({
        "schema": "silver.experiment/report-1",
        "visuals": {"network": "../outside.svg"},
    }))
    with pytest.raises(ValueError, match="escapes"):
        render_experiment_dashboard(report)


def test_report_renderer_rejects_active_svg_and_cli_renders_safe_report(tmp_path, capsys):
    visual = tmp_path / "network.svg"
    visual.write_text('<svg xmlns="http://www.w3.org/2000/svg"><SCRIPT>alert(1)</SCRIPT></svg>')
    report = tmp_path / "experiment-report.json"
    report.write_text(json.dumps({
        "schema": "silver.experiment/report-1",
        "visuals": {"network": "network.svg"},
    }))
    with pytest.raises(ValueError, match="active content"):
        render_experiment_dashboard(report)

    visual.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>safe</text></svg>')
    output = tmp_path / "shared.html"
    assert main(["report", str(report), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["report"] == str(output.resolve())
    assert "safe" in output.read_text()
