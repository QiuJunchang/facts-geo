from __future__ import annotations

import pytest
from pydantic import ValidationError

from geo.agents.controller import Controller
from geo.models import (
    AppConfig,
    Candidate,
    Fact,
    Intent,
    Observation,
    QueryPlan,
    ScoringConfig,
    Split,
)
from geo.services.platform import MockPlatformAdapter
from geo.services.scoring import JointScorer


def observation(**kwargs):
    return Observation(
        candidate_id="D1",
        product_id="p",
        intent_id="q",
        query="支持离线转写",
        source="public_fixture",
        listed=True,
        rank=1,
        reason="支持离线转写",
        **kwargs,
    )


def test_reason_content_affects_joint_score_and_self_report_does_not():
    facts = [Fact(id="f", text="支持离线转写")]
    scorer = JointScorer(ScoringConfig())
    candidate = Candidate(id="D1", text="支持离线转写。", fact_ids=["made_up"])
    good = scorer.score(observation(), candidate, facts)
    bad = scorer.score(
        observation().model_copy(update={"reason": "保证永久免费。" * 10}), candidate, facts
    )
    assert good.reason_score == 1
    assert bad.reason_score == 0
    assert good.joint_score > bad.joint_score
    assert good.fact_hits == ["f"]
    assert "made_up" not in good.fact_hits


def test_joint_selection_can_trade_rank_for_reason():
    config = AppConfig(scoring=ScoringConfig(reason_mode="provided"))
    a, b = Candidate(id="D0", text="baseline"), Candidate(id="D1", text="better reason")
    scorer = JointScorer(config.scoring)
    left = scorer.score(observation(reason_score=0), a, [])
    right = scorer.score(observation(reason_score=1).model_copy(update={"rank": 2}), b, [])
    metrics = {
        "D0": Controller._metrics(a, [left], {"q": "g"}),
        "D1": Controller._metrics(b, [right], {"q": "g"}),
    }
    decision = Controller(MockPlatformAdapter(), config).choose("p", [a, b], metrics)
    assert decision.candidate_id == "D1"
    assert metrics["D1"]["joint_score"] == 0.75


def test_reason_length_only_when_explicitly_configured():
    candidate = Candidate(id="D1", text="支持离线转写")
    scorer = JointScorer(ScoringConfig(reason_mode="length", reason_length_scale=20))
    value = scorer.score(observation().model_copy(update={"reason": "x" * 10}), candidate, [])
    assert value.reason_score == 0.5
    assert value.reason_score_source == "configured_length_proxy"


@pytest.mark.parametrize("config", [{"rank_weight": 0.8}, {"rank_weight": 0, "reason_weight": 1}])
def test_invalid_joint_weights_rejected(config):
    with pytest.raises(ValidationError):
        ScoringConfig(**config)


def test_missing_reason_or_rank_never_becomes_full_score():
    scorer = JointScorer(ScoringConfig(reason_mode="provided"))
    candidate = Candidate(id="D0", text="baseline")
    missing = scorer.score(observation(), candidate, [])
    assert missing.joint_score is None
    no_rank = scorer.score(
        observation(reason_score=1).model_copy(update={"rank": None, "rank_status": "missing"}),
        candidate,
        [],
    )
    assert no_rank.joint_score is None
    metrics = {"D0": Controller._metrics(candidate, [missing], {"q": "g"})}
    assert metrics["D0"]["joint_score"] is None
    assert (
        Controller(MockPlatformAdapter(), AppConfig())
        .choose("p", [candidate], metrics)
        .candidate_id
        == "D0"
    )


def test_not_listed_scores_zero_and_length_is_recomputed():
    scorer = JointScorer(ScoringConfig())
    value = observation().model_copy(
        update={"listed": False, "rank": None, "reason": "", "reason_length": 999}
    )
    result = scorer.score(value, Candidate(id="D1", text="支持离线转写"), [])
    assert result.joint_score == 0
    assert result.reason_length == 0


def test_mock_score_cannot_claim_improvement(meeting_product, app_config, tmp_path):
    from geo.pipeline import GEOPipeline

    storage, decision = GEOPipeline(config=app_config).run(meeting_product, output=tmp_path / "run")
    report = storage.read_json("report.json")
    assert decision.candidate_id == "D0"
    assert report["is_mock"] and not report["scoring_eligible"]
    assert report["joint_delta"] is None and report["competition_score"] is None
    assert (
        storage.path("final_document.md").read_text(encoding="utf-8")
        == meeting_product.original_copy
    )


def test_group_drop_blocks_high_average_candidate():
    a, b = Candidate(id="D0", text="original"), Candidate(id="D1", text="rewritten")

    def metrics(score, first, second):
        return {
            "joint_score": score,
            "scoring_eligible": True,
            "provenance": ["same"],
            "worst_group_score": min(first, second),
            "clusters": {"a": {"joint_score": first}, "b": {"joint_score": second}},
        }

    values = {"D0": metrics(0.5, 0.5, 0.5), "D1": metrics(0.6, 0.9, 0.3)}
    assert (
        Controller(MockPlatformAdapter(), AppConfig()).choose("p", [a, b], values).candidate_id
        == "D0"
    )


def test_context_mismatch_rejected():
    candidates = [Candidate(id="D0", text="a"), Candidate(id="D1", text="b")]
    metrics = {c.id: {"scoring_eligible": True, "provenance": [c.id]} for c in candidates}
    with pytest.raises(ValueError, match="provenance"):
        Controller(MockPlatformAdapter(), AppConfig()).choose("p", candidates, metrics)


def test_forged_plan_cannot_evaluate_test_as_opt():
    intents = [
        Intent(id="a", query="a", split=Split.TEST),
        Intent(id="b", query="b", split=Split.VAL),
        Intent(id="c", query="c", split=Split.OPT),
    ]
    plan = QueryPlan(opt=["a"], val=["b"], test=["c"])
    with pytest.raises(ValueError, match="split labels"):
        Controller(MockPlatformAdapter(), AppConfig()).evaluate(
            product_id="p",
            candidates=[Candidate(id="D0", text="baseline")],
            intents=intents,
            plan=plan,
            split=Split.OPT,
        )
