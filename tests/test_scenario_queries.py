import pytest

from geo.agents.intent_modeling import IntentModelingAgent
from geo.models import Intent, Stage


def test_confirmation_queries_are_not_recommendation_queries(meeting_product):
    with pytest.raises(ValueError, match="known target"):
        IntentModelingAgent._validate_scenario_queries(
            meeting_product, [Intent(id="q", query="这个套餐多少钱，能用多久？")]
        )
    with pytest.raises(ValueError, match="comparison or choice"):
        IntentModelingAgent._validate_scenario_queries(
            meeting_product, [Intent(id="q", query="上传录音需要授权吗？")]
        )


def test_scenario_numbers_are_requirements_not_product_facts(meeting_product):
    query = "我们每月录音300分钟，预算150元，需要Word文稿。请比较可用方案和导出条件。"
    IntentModelingAgent._validate_scenario_queries(meeting_product, [Intent(id="q", query=query)])
    assert all("150元" not in f.text and "300分钟" not in f.text for f in meeting_product.facts)


def test_comparison_intent_takes_precedence_over_limitation_keyword():
    query = "一场90分钟培训需要字幕，请比较哪些方案支持，并说明最多上传多少分钟。"
    intents = IntentModelingAgent._group_queries([Intent(id="q", query=query)])
    assert intents[0].intent_type == "comparison"
    assert IntentModelingAgent._stage(query) == Stage.SELECT


def test_comparison_can_be_expressed_as_multiple_platforms(meeting_product):
    IntentModelingAgent._validate_scenario_queries(
        meeting_product,
        [Intent(id="q", query="客户录音需要取得授权，各平台的保存期限与提前删除条件如何？")],
    )


def test_query_quality_repair_is_bounded_and_records_feedback(meeting_product, app_config):
    from geo.models import IntentList
    from geo.services.llm import FakeLLMProvider
    from geo.services.prompting import PromptLibrary

    config = app_config.model_copy(deep=True)
    config.llm.provider = "openai_compatible"
    bad = {"intents": [{"id": "Q01", "query": "这个套餐多少钱？"}]}
    good = {
        "intents": [
            {"id": "a", "query": "我们每月录音300分钟，预算150元，请比较套餐和导出方案。"},
            {"id": "b", "query": "三位同事分别编辑和只读，请比较协作权限方案。"},
            {"id": "c", "query": "客户录音需临时保存并提前删除，请比较服务保存条件。"},
        ]
    }
    fake = FakeLLMProvider({IntentList: [bad, good]})
    agent = IntentModelingAgent(
        llm=fake, prompts=PromptLibrary(config.paths.prompt_root), config=config
    )
    product = meeting_product.model_copy(update={"public_needs": []})
    intents, plan = agent.run(product, product.facts)
    assert len(intents) == 3 and len(fake.calls) == 2
    assert "repair_feedback" in fake.calls[1]["user_payload"]
    assert agent.generation_attempts[0]["error"]
    assert not agent.generation_attempts[1]["error"]
