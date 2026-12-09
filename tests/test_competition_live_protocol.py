"""Regression cases found during real multi-model runs, using no live network."""

import json
from pathlib import Path

import pytest

from geo.competition.agents import CompetitionAgents
from geo.competition.evaluation import RecommendationEvaluator
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    PublicPool,
    QueryDataset,
    Ranking,
)
from geo.services.llm import FakeLLMProvider, repair_json_key_quotes


def fixture(name, model):
    path = Path(__file__).parents[1] / "examples/competition" / f"{name}.json"
    return model.model_validate_json(path.read_text(encoding="utf-8"))


def answer(*ids):
    return Ranking(recommendations=[{"product_id": pid, "reason": "推荐依据"} for pid in ids])


def test_missing_key_quote_repair_preserves_reason_values():
    raw = (
        '{\n "recommendations": [\n {\n product_id": "a",\n "reason": "原 理由\\n仍保留"\n }\n ]\n}'
    )
    parsed = Ranking.model_validate_json(repair_json_key_quotes(raw))
    assert parsed.recommendations[0].reason == "原 理由\n仍保留"
    valid = json.dumps({"text": 'product_id": 是正文的一部分'}, ensure_ascii=False)
    assert repair_json_key_quotes(valid) == valid


def test_duplicate_repair_receives_trusted_feedback_and_feasible_limit():
    product = fixture("product", CompetitionProduct)
    pool = fixture("pool", PublicPool)
    pool.documents = pool.documents[:3]
    config = CompetitionConfig()
    provider = FakeLLMProvider(
        {Ranking: [answer(product.product_id, product.product_id), answer(product.product_id)]}
    )
    evaluator = RecommendationEvaluator(
        CompetitionAgents(provider, config), product, pool, config, lambda row: None
    )
    candidate = Candidate(id="D0", strategy="original", text=product.original_copy)
    rows = evaluator.evaluate(candidate, fixture("queries", QueryDataset).scenarios[:1])
    assert rows[0]["exposure"]["score"] == 100
    assert len(provider.calls) == 2
    assert provider.calls[0]["user_payload"]["limit"] == 4
    assert "控制器协议校验反馈" in provider.calls[1]["system_prompt"]


def test_online_actual_n_and_practice_top_k_are_different():
    product = fixture("product", CompetitionProduct)
    pool = fixture("pool", PublicPool)
    pool.documents = pool.documents[:3]
    config = CompetitionConfig(recommendation_limit=1, retrieval_k=4)
    provider = FakeLLMProvider({Ranking: answer(product.product_id, pool.documents[0].product_id)})
    evaluator = RecommendationEvaluator(
        CompetitionAgents(provider, config), product, pool, config, lambda row: None
    )
    candidate = Candidate(id="D0", strategy="original", text=product.original_copy)
    queries = fixture("queries", QueryDataset).scenarios[:1]
    row = evaluator.evaluate(candidate, queries)[0]
    assert row["exposure"]["n"] == 2
    assert row["recommendation_limit_exceeded"]
    config.mode = "practice"
    with pytest.raises(ValueError, match="超过limit"):
        evaluator.evaluate(candidate, queries)
