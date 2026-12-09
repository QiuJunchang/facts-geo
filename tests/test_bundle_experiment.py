"""Regression tests for combined exposure, blinded caches and review evidence."""

import threading
from types import SimpleNamespace

import pytest

from geo.competition.bundle import BundleExperiment, text_hash
from geo.competition.bundle_models import JointReview
from geo.competition.models import Candidate, CompetitionConfig, Ranking
from geo.services.llm import LLMError


class StubJudge:
    model = "test-judge"
    base_url = "https://example.invalid/v1"
    wire_api = "responses"
    max_output_tokens = 1000
    reasoning_effort = "low"

    def __init__(self):
        self.calls = []

    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        docs = kwargs["user_payload"]["documents"]
        return Ranking(
            recommendations=[
                {"product_id": docs[-1]["product_id"], "reason": "甲 乙\n丙丁"},
                {"product_id": docs[0]["product_id"], "reason": "戊己庚辛"},
            ]
        )


def fixture(tmp_path, judge=None):
    experiment = BundleExperiment.__new__(BundleExperiment)
    experiment.run = tmp_path
    experiment.config = CompetitionConfig(retrieval_k=3, recommendation_limit=2, workers=3)
    experiment.cache_guard = threading.Lock()
    experiment.cache_locks = {}
    provider = judge or StubJudge()
    experiment.router = SimpleNamespace(get=lambda route: provider)
    bundle = {
        "t1": Candidate(id="SECRET_GPT", strategy="faq", text="个人普通话录音转写与校对"),
        "t2": Candidate(id="SECRET_CLAUDE", strategy="fit", text="团队英语会议录音转写"),
    }
    background = [{"text": "法语培训文字翻译与字幕"}]
    query = {"id": "q1", "group_id": "g1", "theme": "example", "query": "录音转写", "split": "dev"}
    return experiment, bundle, background, query, provider


def test_blind_joint_exposure_and_full_input_cache(tmp_path):
    experiment, bundle, background, query, judge = fixture(tmp_path)
    args = (bundle, background, query, None, "forward")
    result = experiment.evaluate_one(args)
    assert result["team_exposure"] == sum(result["contributions"].values())
    assert len(result["contributions"]) == 2
    assert all(row["n"] == 2 for row in result["exposures"].values())
    assert all(row["reason_chars"] == 4 for row in result["exposures"].values())
    payload = judge.calls[0]["user_payload"]
    assert set(payload) == {"query", "mode", "limit", "documents"}
    assert all(set(d) == {"product_id", "text"} for d in payload["documents"])
    assert "SECRET" not in str(payload)
    assert "family" not in str(payload)
    assert experiment.evaluate_one(args)["team_exposure"] == result["team_exposure"]
    assert len(judge.calls) == 1
    experiment.evaluate_one((bundle, background, query, None, "reverse"))
    assert len(judge.calls) == 2
    changed = {**bundle, "t1": bundle["t1"].model_copy(update={"text": "改写普通话访谈转写"})}
    experiment.evaluate_one((changed, background, query, None, "forward"))
    assert len(judge.calls) == 3


def test_unrecommended_owned_documents_are_zero_contributions(tmp_path):
    experiment, bundle, background, query, _ = fixture(tmp_path)
    # Retrieve the complete pool but return no suitable products.
    experiment.router = SimpleNamespace(
        get=lambda route: SimpleNamespace(
            model="empty",
            base_url="example",
            wire_api="responses",
            max_output_tokens=1000,
            generate_structured=lambda **kwargs: Ranking(recommendations=[]),
        )
    )
    result = experiment.evaluate_one((bundle, background, query, None, "forward"))
    assert result["team_exposure"] == 0
    assert result["contributions"] == {"t1": 0, "t2": 0}


def test_failed_network_is_not_a_zero_score(tmp_path):
    class Failed(StubJudge):
        def generate_structured(self, **kwargs):
            raise LLMError("network unavailable")

    experiment, bundle, background, query, _ = fixture(tmp_path, Failed())
    with pytest.raises(LLMError):
        experiment.evaluate("failed", bundle, background, [query], [None])
    assert not (tmp_path / "evaluations/failed.json").exists()


def test_invalid_ranking_is_saved_and_corrected_with_trusted_feedback(tmp_path):
    class DuplicateFirst(StubJudge):
        def generate_structured(self, **kwargs):
            response = super().generate_structured(**kwargs)
            if len(self.calls) == 1:
                response.recommendations.append(response.recommendations[0])
            return response

    experiment, bundle, background, query, judge = fixture(tmp_path, DuplicateFirst())
    row = experiment.evaluate_one((bundle, background, query, None, "forward"))
    assert row["team_exposure"] >= 0
    assert len(judge.calls) == 2
    assert "控制器协议校验反馈" in judge.calls[1]["system_prompt"]
    assert judge.calls[0]["user_payload"] == judge.calls[1]["user_payload"]
    assert len(list((tmp_path / "invalid_rankings").glob("*.json"))) == 1


def test_online_excess_recommendations_use_actual_n_without_truncation(tmp_path):
    class OverRequested(StubJudge):
        def generate_structured(self, **kwargs):
            self.calls.append(kwargs)
            return Ranking(
                recommendations=[
                    {"product_id": doc["product_id"], "reason": "实际理由"}
                    for doc in kwargs["user_payload"]["documents"]
                ]
            )

    experiment, bundle, background, query, judge = fixture(tmp_path, OverRequested())
    row = experiment.evaluate_one((bundle, background, query, None, "forward"))
    assert row["recommendation_limit_exceeded"]
    assert row["requested_recommendation_limit"] == 2
    assert len(row["ranking"]["recommendations"]) == 3
    assert all(e["n"] == 3 for e in row["exposures"].values())
    assert len(judge.calls) == 1


def test_duplicate_corpus_documents_cannot_inflate_pool(tmp_path):
    experiment, bundle, background, _, _ = fixture(tmp_path)
    background.append({"text": "个 人普通话录音转写与校对"})
    assert text_hash(background[-1]["text"]) == text_hash(bundle["t1"].text)
    with pytest.raises(ValueError, match="duplicate"):
        experiment.pool(bundle, background)


def test_combined_review_binds_actual_sentence_evidence(tmp_path, monkeypatch):
    from geo.competition.models import CompetitionProduct

    product = CompetitionProduct(
        product_id="t3",
        name="测试",
        original_copy="原文",
        source="fixture",
        facts=[{"id": f"F{i:02d}", "text": f"事实{i}"} for i in range(1, 17)],
    )
    candidate = Candidate(id="A", strategy="faq", text="这是被审核的实际句子。")
    monkeypatch.setattr("geo.competition.bundle.hard_issues", lambda *args, **kwargs: [])
    response = JointReview(
        facts=[
            {
                "fact_id": f"F{i:02d}",
                "verdict": "supported",
                "excerpts": [],
                "evidence_ids": ["S001"],
                "explanation": "fixture evidence",
            }
            for i in range(1, 17)
        ],
        unsupported_claims=[],
        content_allow=True,
        content_issues=[],
    )
    experiment = BundleExperiment.__new__(BundleExperiment)
    experiment.run, experiment.products = tmp_path, {"t3": product}
    experiment.router = SimpleNamespace(
        primary=SimpleNamespace(generate_structured=lambda **kwargs: response.model_copy(deep=True))
    )
    result = experiment.review("t3", candidate)
    assert result["passed"]
    assert len(result["content_reviews"]) == 1
    assert all(r["excerpts"] == [candidate.text] for r in result["fact_review"]["facts"])
    response.facts[0].evidence_ids = ["S999"]
    rejected = experiment.review("t3", candidate.model_copy(update={"id": "B"}))
    assert not rejected["passed"]
    assert "证据" in " ".join(rejected["hard_issues"])


def test_mixed_language_uncertainty_is_not_an_unsupported_negative():
    from pathlib import Path

    from geo.competition.bundle import read
    from geo.competition.models import CompetitionProduct
    from geo.competition.validation import hard_issues

    root = Path(__file__).resolve().parents[1]
    product = CompetitionProduct.model_validate(read(root / "examples/competition/product.json"))
    base = product.original_copy
    issue = "不保证混合语言效果不能改成不支持混合语言"
    assert issue not in hard_issues(base + "也不能据此保证混合语言录音的识别效果。", product)
    assert issue in hard_issues(base + "本服务不能处理混合语言录音。", product)
