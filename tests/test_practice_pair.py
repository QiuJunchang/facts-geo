"""Practice-only scoring, public-query provenance and Top5 protocol boundaries."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from geo.competition.models import Ranking
from geo.competition.practice_pair import (
    PracticeRanking,
    naming_only_false_rejection,
    practice_summary,
    public_queries,
)
from geo.competition.scoring import exposure_scores


def observation(ranking):
    exposures = exposure_scores(ranking, "online")
    return {
        "query_id": "q1",
        "owned_ids": {"P01": "a", "P02": "b"},
        "exposures": {pid: row.model_dump() for pid, row in exposures.items()},
    }


def test_practice_preview_omits_n_and_keeps_reason_rank():
    answer = Ranking(
        recommendations=[
            {"product_id": "x", "reason": "甲" * 50},
            {"product_id": "a", "reason": "理 由\n" * 30},
            {"product_id": "y", "reason": "乙" * 40},
            {"product_id": "z", "reason": "丙" * 50},
        ]
    )
    result = practice_summary("preview", [observation(answer)])
    assert result["individual"]["P01"]["preview_mean"] == pytest.approx(15)
    assert result["individual"]["P01"]["formal_formula_mean"] == pytest.approx(60)
    assert result["individual"]["P02"]["preview_mean"] == 0
    assert result["individual"]["P02"]["mean_rank_if_listed"] is None


def test_empty_recommendations_count_as_zero_but_missing_evaluation_is_an_error():
    row = observation(Ranking(recommendations=[]))
    assert practice_summary("no_suitable", [row])["team_preview_mean"] == 0
    with pytest.raises(ValueError, match="Missing"):
        practice_summary("not_run", [])


def test_practice_top5_schema_does_not_apply_to_formal_online():
    response = {
        "recommendations": [{"product_id": str(i), "reason": "有根据的理由"} for i in range(6)]
    }
    with pytest.raises(ValidationError):
        PracticeRanking.model_validate(response)
    assert len(Ranking.model_validate(response).recommendations) == 6


def test_public_practice_queries_are_disjoint_and_marked_previously_exposed():
    data = public_queries(Path(__file__).resolve().parents[1])
    assert data["previously_exposed"] is True
    for split, count in [("dev", 18), ("val", 6), ("test", 6)]:
        subset = [q for q in data["queries"] if q["split"] == split]
        assert len(subset) == count
        assert len({q["theme"] for q in subset}) == 6
    assert data["queries"][0]["split"] == "dev"
    assert len({q["group_id"] for q in data["queries"]}) == 30


def test_naming_policy_recheck_cannot_bypass_real_fact_or_effect_issues():
    check = {
        "passed": False,
        "fact_review": {
            "facts": [{"verdict": "supported"} for _ in range(16)],
            "unsupported_claims": ["新增产品名称未出现在原文"],
        },
        "hard_issues": ["产品名称无依据", "本地内容审核拒绝"],
    }
    assert naming_only_false_rejection(check)
    check["fact_review"]["unsupported_claims"].append("宣称识别准确率提升")
    assert not naming_only_false_rejection(check)
    check["fact_review"]["unsupported_claims"].pop()
    check["fact_review"]["facts"][0]["verdict"] = "contradicted"
    assert not naming_only_false_rejection(check)
