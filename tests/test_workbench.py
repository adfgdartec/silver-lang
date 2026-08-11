from silverlang import explain_source, human_summary, teach_network


SOURCE = """
fn main():
    value = 5 * 9
    return value
"""


def test_explain_source_returns_the_human_workbench_view(tmp_path):
    study = explain_source(SOURCE)
    outputs = study.write(tmp_path)

    assert study.summary()["result"] == 45
    assert human_summary(study).startswith("result=45")
    assert outputs["manifest"].exists()
    assert outputs["pipeline"].read_text(encoding="utf-8").startswith("<svg")
    assert outputs["trace"].read_text(encoding="utf-8").startswith("<svg")


def test_teach_network_returns_full_focus_and_code_views(tmp_path):
    study = teach_network()
    outputs = study.write(tmp_path)
    summary = study.summary()

    assert summary["selected_neuron"].startswith("dense_1")
    assert "Focused zoom view" in study.focus_svg
    assert "Silver model intent" in study.code_svg
    assert "prediction=" in human_summary(study)
    assert outputs["full"].exists()
    assert outputs["focus"].exists()
    assert outputs["code"].exists()
