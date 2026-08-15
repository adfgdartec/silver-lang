from silverlang.frontend.ast import ModelDef
from silverlang.modeling import plan_model


def test_silver_model_definition_becomes_runtime_plan():
    plan = plan_model(ModelDef("tiny", vocab=64, hidden=32, layers=2))
    assert plan.to_dict()["architecture"] == "transformer"
    assert plan.to_dict()["config"]["hidden_size"] == 32
