from __future__ import annotations

import json

import httpx
import pytest

from geo.models import Candidate, CandidateList, Observation, RecommendationList
from geo.pipeline import GEOPipeline
from geo.services.llm import BudgetExceeded, FakeLLMProvider, LLMError, OpenAICompatibleProvider
from geo.services.platform import LLMProxyAdapter, PlatformError
from geo.services.scoring import JointScorer


def proxy(app_config, tmp_path, responses):
    path = tmp_path / "public.json"
    path.write_text(
        json.dumps([{"product_id": "background", "text": "公开背景产品正文"}]), encoding="utf-8"
    )
    app_config.platform.context_path = str(path)
    fake = FakeLLMProvider({RecommendationList: responses})
    return LLMProxyAdapter(app_config, fake), fake


def test_proxy_extracts_rank_and_reason_from_generated_list(app_config, tmp_path):
    adapter, fake = proxy(
        app_config,
        tmp_path,
        {
            "recommendations": [
                {"product_id": "background", "reason": "背景产品符合需求"},
                {"product_id": "target", "reason": "支持普通话转写"},
            ]
        },
    )
    for candidate in [Candidate(id="D0", text="原文"), Candidate(id="D1", text="改写文")]:
        result = adapter.probe(
            product_id="target", candidate=candidate, intent_id="q", query="如何转写", run=1
        )
        assert result.rank == 2 and result.reason == "支持普通话转写"
        assert result.raw_response["recommendations"][1]["product_id"] == "target"
        assert result.context_hash and result.is_mock  # injected Fake must remain visibly synthetic
    inputs = [call["user_payload"]["products"] for call in fake.calls]
    assert [p["product_id"] for p in inputs[0]] == [p["product_id"] for p in inputs[1]]
    assert next(p for p in inputs[0] if p["product_id"] == "background") == next(
        p for p in inputs[1] if p["product_id"] == "background"
    )


@pytest.mark.parametrize("ids", [["target", "target"], ["unknown"]])
def test_proxy_rejects_duplicate_or_unknown_products(app_config, tmp_path, ids):
    adapter, _ = proxy(
        app_config,
        tmp_path,
        {"recommendations": [{"product_id": p, "reason": "reason"} for p in ids]},
    )
    with pytest.raises(PlatformError, match="duplicate or unknown"):
        adapter.probe(
            product_id="target",
            candidate=Candidate(id="D0", text="原文"),
            intent_id="q",
            query="query",
            run=1,
        )


def test_missing_comparison_context_does_not_fabricate_rank(app_config):
    fake = FakeLLMProvider()
    adapter = LLMProxyAdapter(app_config, fake)
    candidate = Candidate(id="D0", text="原文")
    result = adapter.probe(
        product_id="target", candidate=candidate, intent_id="q", query="query", run=1
    )
    scored = JointScorer(app_config.scoring).score(result, candidate, [])
    assert scored.rank is None and scored.joint_score is None
    assert scored.rank_status == "missing" and not fake.calls


def test_proxy_handles_not_recommended(app_config, tmp_path):
    adapter, _ = proxy(app_config, tmp_path, {"recommendations": []})
    candidate = Candidate(id="D0", text="原文")
    result = adapter.probe(
        product_id="target", candidate=candidate, intent_id="q", query="query", run=1
    )
    scored = JointScorer(app_config.scoring).score(result, candidate, [])
    assert not scored.listed and scored.joint_score == 0


def provider(handler, **kwargs):
    client = OpenAICompatibleProvider(
        base_url="https://fixture.invalid/v1",
        model="fixture",
        api_key="not-a-real-key",
        max_retries=2,
        timeout_seconds=1,
        **kwargs,
    )
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def call(client, text="original"):
    return client.generate_structured(
        system_prompt="Return candidates",
        user_payload={"text": text},
        response_model=CandidateList,
        temperature=0,
        seed=1,
    )


def success(request):
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": json.dumps({"candidates": [{"id": "D1", "text": "copy"}]})}}
            ],
            "usage": {"total_tokens": 20},
        },
    )


@pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "qwen-fixture"])
def test_thinking_flag_uses_provider_specific_protocol(model):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return success(request)

    client = provider(handler, enable_thinking=False)
    client.model = model
    call(client)
    if model.startswith("deepseek"):
        assert sent[0]["thinking"] == {"type": "disabled"}
        assert "enable_thinking" not in sent[0]
    else:
        assert sent[0]["enable_thinking"] is False
        assert "thinking" not in sent[0]


def test_llm_cache_includes_document_and_budget_counts_requests():
    client = provider(success, max_total_calls=2)
    call(client)
    call(client)
    call(client, "changed")
    assert client.usage["calls"] == 2 and client.usage["cache_hits"] == 1
    assert client.usage["reported_tokens"] == 40
    with pytest.raises(BudgetExceeded):
        call(client, "third document")
    assert client.usage["calls"] == 2


def test_token_reservation_refuses_before_any_request():
    client = provider(success, max_total_tokens=1)
    with pytest.raises(BudgetExceeded):
        call(client)
    assert client.usage["calls"] == 0


def test_authentication_failure_is_not_retried_or_echoed():
    client = provider(lambda request: httpx.Response(401, text="secret response"))
    with pytest.raises(LLMError) as exc:
        call(client)
    assert client.usage["calls"] == 1
    assert "secret response" not in str(exc.value)


def test_transient_failure_retries_within_shared_budget(monkeypatch):
    monkeypatch.setattr("geo.services.llm.time.sleep", lambda _: None)
    client = provider(lambda request: httpx.Response(503), max_total_calls=1)
    with pytest.raises(BudgetExceeded):
        call(client)
    assert client.usage["calls"] == 1


def test_budget_is_restored_for_staged_execution(meeting_product, app_config, tmp_path):
    first = provider(success, max_total_calls=1)
    pipeline = GEOPipeline(config=app_config, llm=first)
    storage = pipeline.create_run(meeting_product, output=tmp_path / "run")
    call(first)
    second = provider(success, max_total_calls=1)
    resumed = GEOPipeline(config=app_config, llm=second)
    resumed.resume(storage, "analyze")
    with pytest.raises(BudgetExceeded):
        call(second, "uncached request")
    assert second.usage["calls"] == 1


def test_multiple_rounds_early_stop_and_heldout_only_once(meeting_product, app_config, tmp_path):
    class FixtureAdapter:
        def __init__(self):
            self.calls = []

        def probe(self, *, product_id, candidate, intent_id, query, run):
            self.calls.append((candidate.id, query, run))
            return Observation(
                product_id=product_id,
                candidate_id=candidate.id,
                intent_id=intent_id,
                query=query,
                run=run,
                source="public_fixture",
                listed=True,
                rank=1,
                reason="支持普通话和英语实时转写",
                reason_score=0.9 if candidate.strategy == "fact_first" else 0.1,
            )

    app_config.scoring.reason_mode = "provided"
    app_config.pipeline.max_rounds = 3
    adapter = FixtureAdapter()
    pipeline = GEOPipeline(config=app_config, platform=adapter)
    storage, decision = pipeline.run(meeting_product, output=tmp_path / "run")
    assert decision.candidate_id == "D1"
    assert storage.path("rounds/2/metrics.json").exists()
    assert not storage.path("rounds/3/candidates.json").exists()
    intents = storage.read_json("intents/intents.json")
    heldout = {i["query"] for i in intents if i["split"] != "opt"}
    assert len([entry for entry in adapter.calls if entry[1] in heldout]) == 2
    assert all(c == "D1" for c, q, _ in adapter.calls if q in heldout)
    assert storage.read_json("report.json")["joint_delta"] > 0
