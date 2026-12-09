import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from geo.competition.agents import CompetitionAgents
from geo.competition.demo import DemoProvider
from geo.competition.editorial import (
    angle_payload,
    prepare_editorial_plan,
    synthesis_parents,
    synthesize_candidate,
    validate_plan,
)
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    ResearchConfig,
)
from geo.competition.research import measured_best, search_strategies
from geo.competition.routing import ProviderRouter
from geo.competition.validation import hard_issues
from geo.services.llm import LLMError

ROOT = Path(__file__).parents[1]


def product_fixture():
    return CompetitionProduct.model_validate_json(
        (ROOT / "examples/competition/product.json").read_text(encoding="utf-8")
    )


def config(**kwargs):
    return CompetitionConfig(
        strategies=["faq", "fit", "structured"],
        research={"enabled": True},
        editorial={"enabled": True},
        **kwargs,
    )


def test_planning_is_source_only_cached_and_bound_to_fact_version(tmp_path):
    product, provider, cfg = product_fixture(), DemoProvider(), config()
    plan = prepare_editorial_plan(product, cfg, provider, tmp_path)
    assert len(provider.calls) == 1
    assert set(provider.calls[0]["user_payload"]) == {"facts", "original_copy", "strategies"}
    assert prepare_editorial_plan(product, cfg, provider, tmp_path) == plan
    assert len(provider.calls) == 1
    assert angle_payload(plan, "fit")["editorial_angle"]["strategy"] == "fit"
    assert angle_payload(plan, "synthesis") == {}
    changed = product.model_copy(deep=True)
    changed.facts[0].text += "不同事实版本"
    with pytest.raises(ValueError, match="快照"):
        prepare_editorial_plan(changed, cfg, provider, tmp_path)


@pytest.mark.parametrize(
    "defect", ["unknown_fact", "missing_fact", "repeated_angle", "wrong_strategy"]
)
def test_editorial_plan_rejects_invalid_source_bindings(tmp_path, defect):
    product, cfg = product_fixture(), config()
    plan = prepare_editorial_plan(product, cfg, DemoProvider(), tmp_path)
    if defect == "unknown_fact":
        plan.angles[0].opening_fact_ids = ["F01", "F99"]
    elif defect == "missing_fact":
        plan.angles[0].ordered_fact_ids[-1] = "F01"
    elif defect == "repeated_angle":
        plan.angles[0].main_angle = plan.angles[1].main_angle
    else:
        plan.angles[0].strategy = "synthesis"
    with pytest.raises(ValueError):
        validate_plan(plan, product, cfg.strategies)


def test_synthesis_sources_keep_opt_best_and_diversity_but_exclude_baseline_and_copies():
    candidates = [
        Candidate(id="D0", text="原文", strategy="original"),
        Candidate(id="A", text="最高稿", strategy="faq", family="gpt"),
        Candidate(id="B", text="最高稿", strategy="structured", family="qwen"),
        Candidate(id="C", text="同类稿", strategy="faq", family="gpt"),
        Candidate(id="D", text="其他主线", strategy="fit", family="claude"),
    ]
    scores = {c.id: {"score": 100 - index} for index, c in enumerate(candidates)}
    assert [c.id for c in synthesis_parents(candidates, scores, "score", 3)] == ["A", "D", "C"]


@pytest.mark.parametrize("failure", ["facts", "review_unavailable", "request_unavailable"])
def test_synthesis_must_pass_normal_review_and_failures_are_checkpointed(tmp_path, failure):
    product, cfg = product_fixture(), config(repair_attempts=0)

    class Provider(DemoProvider):
        def generate_structured(self, **kwargs):
            if failure == "request_unavailable" and kwargs["response_model"] is Draft:
                self.calls.append({"response_model": "Draft"})
                raise LLMError("unavailable")
            return super().generate_structured(**kwargs)

    provider = Provider()
    verifier = (
        CompetitionAgents(provider, cfg)
        if failure == "facts"
        else SimpleNamespace(
            verify=lambda product, text: {"passed": False, "review_unavailable": True}
        )
    )
    parents = [
        Candidate(id="A", strategy="faq", text="甲"),
        Candidate(id="B", strategy="fit", text="乙"),
    ]
    kwargs = dict(
        parents=parents,
        context={"original_copy": "太短的正文"},
        product=product,
        config=cfg,
        router=ProviderRouter(cfg, provider),
        verifier=verifier,
        output=tmp_path,
    )
    assert synthesize_candidate(**kwargs) is None
    record = json.loads((tmp_path / "research/synthesis.json").read_text(encoding="utf-8"))
    assert record["status"] == {"facts": "rejected"}.get(failure, failure)
    count = len(provider.calls)
    assert synthesize_candidate(**kwargs) is None
    assert len(provider.calls) == count
    assert not (tmp_path / "candidates/C_COMBINED.json").exists()


@pytest.mark.parametrize("synthesis_score, expected", [(2, "A"), (20, "C_COMBINED")])
def test_synthesis_is_rescored_without_bonus_and_can_win_or_lose(synthesis_score, expected):
    initial = [Candidate(id="A", text="初稿", strategy="fit")]
    combined = Candidate(id="C_COMBINED", text="综合稿", strategy="synthesis")
    evaluated, saved = [], {}

    def evaluate(candidates, round_index):
        evaluated.append(([c.id for c in candidates], round_index))
        return {c.id: {"score": synthesis_score if c.id == combined.id else 10} for c in candidates}

    result = search_strategies(
        initial,
        ResearchConfig(refinement_rounds=0),
        "score",
        evaluate,
        lambda plans: [],
        saved.__setitem__,
        combine=lambda candidates, scores: [combined],
    )
    assert evaluated == [(["A"], 0), (["A", "C_COMBINED"], 1)]
    assert measured_best(result.candidates, result.scores, "score").id == expected
    assert saved["synthesis_admission.json"]["accepted_ids"] == ["C_COMBINED"]


def test_duplicate_synthesis_does_not_crowd_pool_or_trigger_reranking():
    initial = [Candidate(id="A", text="相同 正文", strategy="faq")]
    calls, saved = [], {}

    def evaluate(candidates, round_index):
        calls.append(round_index)
        return {c.id: {"score": 1} for c in candidates}

    result = search_strategies(
        initial,
        ResearchConfig(refinement_rounds=0),
        "score",
        evaluate,
        lambda plans: [],
        saved.__setitem__,
        combine=lambda candidates, scores: [
            Candidate(id="C_COMBINED", text="相同正文", strategy="synthesis")
        ],
    )
    assert calls == [0]
    assert result.candidates == initial
    assert saved["synthesis_admission.json"]["accepted_ids"] == []


def test_fact16_gate_uses_current_product_instead_of_previous_package():
    product = product_fixture()
    original = product.original_copy
    original_f16 = next(f for f in product.facts if f.id == "F16")
    old_text = original_f16.text
    original_f16.text = "不自动生成会议摘要、决议或行动项，不提供翻译；转写结果需要用户复核。"
    candidate = original.replace(old_text, original_f16.text)
    candidate = (
        candidate.replace("金额", "数额")
        .replace("日期", "时间")
        .replace("姓名", "称呼")
        .replace("会议结论", "会议内容")
    )
    assert not any("F16缺少" in issue for issue in hard_issues(candidate, product))


def test_fusion_requires_search_and_valid_generator_route():
    with pytest.raises(ValidationError, match="research"):
        CompetitionConfig(editorial={"enabled": True})
    with pytest.raises(ValidationError, match="synthesis_generator"):
        CompetitionConfig(
            research={"enabled": True},
            editorial={"enabled": True, "synthesis_generator": "missing"},
        )
