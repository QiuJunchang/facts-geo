from geo.models import Candidate, Fact, Product
from geo.pipeline import GEOPipeline


def test_original_limit_and_role_words_are_not_scope_expansion(app_config):
    text = "协作权限分为所有者、编辑者和只读者。单个文件不得超过200MB。不保证识别准确。"
    facts = [
        Fact(id="F1", text="协作权限分为所有者、编辑者和只读者"),
        Fact(id="F2", text="单个文件不得超过200MB", limitations=["200MB"]),
    ]
    product = Product(product_id="p", name="p", fact_version="v1", original_copy=text, facts=facts)
    result = GEOPipeline(config=app_config).verifier.check(
        product, facts, Candidate(id="D0", text=text)
    )
    assert result.passed, result.issues


def test_original_explanation_does_not_authorize_new_capability(app_config):
    facts = [Fact(id="F1", text="必须联网使用", limitations=["联网"])]
    product = Product(
        product_id="p", name="p", fact_version="v1", original_copy="必须联网使用。", facts=facts
    )
    result = GEOPipeline(config=app_config).verifier.check(
        product, facts, Candidate(id="D1", text="必须联网使用。支持离线转写。")
    )
    assert not result.passed


def test_recommendation_text_alias_preserves_actual_generated_reason():
    from geo.models import RecommendationList

    result = RecommendationList.model_validate(
        {"recommendations": [{"product_id": "p", "text": "必须联网使用"}]}
    )
    assert result.recommendations[0].reason == "必须联网使用"
    assert result.model_dump()["recommendations"][0]["reason"] == "必须联网使用"
