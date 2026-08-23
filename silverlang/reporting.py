"""Standalone visual reports for complete Silver experiments."""

from html import escape
import json
from pathlib import Path
import re
from typing import Any, Mapping
from xml.etree import ElementTree


def render_experiment_dashboard(
    report_path: str | Path, *, output: str | Path | None = None,
) -> Path:
    """Render a self-contained HTML dashboard from a Silver experiment report."""
    source = Path(report_path).resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != "silver.experiment/report-1":
        raise ValueError("expected a silver.experiment/report-1 JSON object")
    visuals = {}
    for name, relative in value.get("visuals", {}).items():
        visual_path = (source.parent / str(relative)).resolve()
        if source.parent != visual_path.parent and source.parent not in visual_path.parents:
            raise ValueError("visual path escapes the experiment directory")
        if visual_path.suffix.lower() != ".svg":
            raise ValueError("experiment visuals must be SVG files")
        visuals[str(name)] = _safe_svg(visual_path.read_text(encoding="utf-8"))
    target = Path(output).resolve() if output is not None else source.with_name("visual-report.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(experiment_dashboard_html(value, visuals), encoding="utf-8")
    return target


def experiment_dashboard_html(
    report: Mapping[str, Any], visuals: Mapping[str, str]
) -> str:
    config = report.get("config", {})
    run = report.get("run", {})
    training = report.get("training", {})
    health = report.get("health", {})
    model = report.get("model", {})
    cards = [
        ("Run", run.get("id", "—"), run.get("state", "—")),
        ("Health", "%s/100" % health.get("score", "—"), health.get("status", "—")),
        ("Best epoch", training.get("best_epoch", "—"), "loss %s" % _number(training.get("best_loss"))),
        ("Parameters", _integer(model.get("parameters")), "%s trainable" % _integer(model.get("trainable_parameters"))),
    ]
    ordered = (
        ("feature_flow", "1 · Data becomes a tensor"),
        ("network", "2 · Every layer is exposed"),
        ("layer_health", "3 · Activations and gradients are diagnosed"),
        ("training_health", "4 · Learning behavior is explained"),
        ("run_timeline", "5 · The complete run is replayable"),
        ("decision_guide", "6 · Evidence becomes the next experiment"),
    )
    sections = "".join(
        '<section><h2>%s</h2><div class="visual">%s</div></section>' % (
            escape(title), svg,
        ) for key, title in ordered if (svg := visuals.get(key))
    )
    card_html = "".join(
        '<div class="card"><div class="label">%s</div><div class="big">%s</div>'
        '<div class="detail">%s</div></div>' % (
            escape(str(label)), escape(str(value)), escape(str(detail)),
        ) for label, value, detail in cards
    )
    name = escape(str(config.get("name", "Silver experiment")))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} · Silver visual inspection</title>
<style>
:root{{color-scheme:dark;font-family:Inter,ui-sans-serif,system-ui,sans-serif;background:#070b10;color:#edf4fc}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 70px 0,#172234 0,#070b10 42%);line-height:1.5}}
main{{width:min(1180px,94vw);margin:auto;padding:64px 0 100px}}header{{padding:36px;border:1px solid #26394c;border-radius:24px;background:#0d151f}}
.eyebrow{{color:#69defd;font-size:12px;letter-spacing:.16em;text-transform:uppercase}}.hero{{font-size:clamp(34px,6vw,68px);line-height:1;margin:.2em 0}}
.sub{{color:#aab9c9;max-width:760px}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0 42px}}.card{{background:#101923;border:1px solid #26394c;border-radius:16px;padding:18px}}
.label{{color:#8295aa;font-size:11px;text-transform:uppercase;letter-spacing:.12em}}.big{{font-size:24px;font-weight:750;color:#f5f8fc}}.detail{{color:#9b7dff;font-size:12px}}
section{{margin-top:42px}}h2{{font-size:22px}}.visual{{overflow:auto;border:1px solid #203345;border-radius:24px;background:#0a1017;padding:8px}}.visual svg{{display:block;width:100%;height:auto}}
footer{{color:#708398;margin-top:42px}}@media(max-width:760px){{.cards{{grid-template-columns:1fr 1fr}}header{{padding:24px}}}}
</style></head><body><main><header><div class="eyebrow">Silver · visual neural inspection</div><h1 class="hero">{name}</h1>
<p class="sub">A real, inspectable path from dataset columns to tensors, layers, activations, gradients, training health, and replayable run events.</p></header>
<div class="cards">{card_html}</div>{sections}<footer>Generated locally by Silver from versioned experiment artifacts. No telemetry or hosted dashboard required.</footer>
</main></body></html>"""


def _number(value: Any) -> str:
    try:
        return "%.4g" % float(value)
    except (TypeError, ValueError):
        return "—"


def _safe_svg(value: str) -> str:
    """Reject active SVG content before embedding it in a standalone report."""
    try:
        root = ElementTree.fromstring(value)
    except ElementTree.ParseError as error:
        raise ValueError("experiment visual is not valid SVG") from error
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError("experiment visual must have an SVG root")
    dangerous = {"script", "foreignobject", "iframe", "object", "embed"}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1].lower() in dangerous:
            raise ValueError("experiment visual contains active content")
        for attribute, attribute_value in element.attrib.items():
            local = attribute.rsplit("}", 1)[-1].lower()
            if local.startswith("on") or (
                local == "href" and re.match(r"\s*(?:https?:|data:|javascript:)", attribute_value, re.I)
            ):
                raise ValueError("experiment visual contains active content")
    if re.search(r"(?:javascript\s*:|@import|url\s*\()", value, re.I):
        raise ValueError("experiment visual contains active content")
    return value


def _integer(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"
