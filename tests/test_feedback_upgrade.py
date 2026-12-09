import json
from pathlib import Path

import httpx
import pytest

from geo.competition.feedback import (
    analyze_website_feedback,
    feedback_fragment_pool,
    feedback_queries,
)
from geo.competition.models import CompetitionProduct, Draft, QueryDataset
from geo.competition.validation import hard_issues
from geo.services.llm import OpenAICompatibleProvider, repair_json_key_quotes

ROOT = Path(__file__).parents[1]


def website_sample():
    recs = [
        {
            "candidate_id": "cheap",
            "reason": "甲" * 115,
            "evidence": [{"fact_id": "F01", "quote": "套餐价格79元。"}],
        },
        {"candidate_id": "ours2", "reason": "乙" * 85, "evidence": []},
        {"candidate_id": "ours1", "reason": "丙" * 85, "evidence": []},
        {
            "candidate_id": "fixed",
            "reason": "丁" * 75,
            "evidence": [{"fact_id": "F02", "quote": "套餐300分钟。"}],
        },
        {
            "candidate_id": "last",
            "reason": "戊" * 75,
            "evidence": [{"fact_id": "F06", "quote": "支持DOCX导出。"}],
        },
    ]
    return {
        "query_id": "public_budget_01",
        "products": {
            pid: {
                "answer": {"recommendations": recs},
                "target_candidate_id": cid,
                "gate": {"status": "allow"},
                "metrics": {"retrieval_hit": 1},
                "score": 100 * 85 / 435 / rank,
            }
            for pid, cid, rank in [("P01", "ours1", 3), ("P02", "ours2", 2)]
        },
    }


def test_website_score_and_repeated_answer_are_separate_from_formal_formula():
    diagnosis = analyze_website_feedback(website_sample())
    assert diagnosis["unique_answer_count"] == 1
    assert diagnosis["products"]["P01"]["recomputed_preview_score"] == pytest.approx(
        6.513409961685824
    )
    assert diagnosis["products"]["P01"]["formal_formula_equivalent"] == pytest.approx(
        32.56704980842912
    )
    assert diagnosis["products"]["P02"]["matches_preview_without_n"]


def test_competitor_pool_uses_quotes_not_generated_reasons_or_other_own_product():
    pool = feedback_fragment_pool(website_sample())
    assert len(pool.documents) == 3
    text = "\n".join(doc.text for doc in pool.documents)
    assert "套餐价格79元。" in text
    assert "甲" not in text and "乙" not in text and "丙" not in text


def test_observed_website_query_is_moved_out_of_test_before_generation():
    dataset = QueryDataset.model_validate_json(
        (ROOT / "examples/competition/queries.json").read_text(encoding="utf-8")
    )
    moved = feedback_queries(dataset)
    assert next(q for q in moved.scenarios if q.id == "Q1_1").split == "opt"
    assert next(q for q in dataset.scenarios if q.id == "Q1_1").split == "test"
    assert len([q for q in moved.scenarios if q.split == "test"]) == 6


def test_response_wire_uses_json_input_and_responses_usage_fields():
    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="test-sol",
        api_key="dummy",
        max_retries=0,
        timeout_seconds=10,
        wire_api="responses",
        reasoning_effort="low",
    )

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/responses"
        assert "JSON" in body["input"][0]["content"][0]["text"]
        assert "temperature" not in body and "seed" not in body
        return httpx.Response(
            200,
            json={
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": '{"text":"ok"}'}],
                    },
                ],
                "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            },
        )

    provider._client = httpx.Client(transport=httpx.MockTransport(respond))
    result = provider.generate_structured(
        system_prompt="Return JSON", user_payload={}, response_model=Draft, temperature=0, seed=42
    )
    assert result.text == "ok"
    assert provider.usage["prompt_tokens"] == 11
    assert provider.usage["completion_tokens"] == 7


@pytest.mark.parametrize(
    "unsupported",
    [
        "所有者适合管理席位与权限。",
        "成员可以按时间位置直接跳到需要核对的发言片段。",
        "系统不会自动合并不同会议的内容。",
        "说话人数也不影响额度。",
    ],
)
def test_preselection_rejects_unsupported_features_even_if_model_review_allowed(unsupported):
    raw = json.loads((ROOT / "data/audio_package_20261201/target.json").read_text(encoding="utf-8"))
    product = CompetitionProduct(
        product_id="local_audit",
        name="audit",
        facts=[{"id": f["id"], "text": f["text"]} for f in raw["facts"]],
        original_copy=raw["original_copy"],
        source="test fixture",
    )
    assert not hard_issues(product.original_copy, product)
    assert hard_issues(product.original_copy + "\n" + unsupported, product)


def test_json_syntax_repairs_preserve_reason_characters_and_reject_nul():
    malformed = '{\n"recommendations":[{\n"product_id":"local_test,\n"reason":"第一行\n第二行"}]} '
    repaired = json.loads(repair_json_key_quotes(malformed))
    assert repaired == {
        "recommendations": [{"product_id": "local_test", "reason": "第一行\n第二行"}]
    }
    malformed_nul = '{"text":"a\x00b"}'
    assert repair_json_key_quotes(malformed_nul) == malformed_nul
