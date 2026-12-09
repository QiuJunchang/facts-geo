import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from geo.competition.agents import CompetitionAgents
from geo.competition.demo import DemoProvider
from geo.competition.draft_reuse import validate_source
from geo.competition.evaluation import RecommendationEvaluator, evaluate_candidates
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    ModelRoute,
    PublicPool,
    QueryDataset,
    Ranking,
    ResearchConfig,
)
from geo.competition.pipeline import CompetitionPipeline
from geo.competition.research import (
    intent_plan,
    measured_best,
    metric_key,
    search_strategies,
    strategy_archive,
)
from geo.competition.strategies import RESEARCH_STRATEGIES, writing_brief
from geo.services.llm import FakeLLMProvider

ROOT = Path(__file__).parents[1]


def test_writer_draft_reuse_allows_reviewer_change_but_not_writer_or_facts():
    import copy

    cfg = CompetitionConfig.model_dump(CompetitionConfig())
    previous = {"config": cfg, "task_sources": {"129": "frozen"}, "prompts": "frozen"}
    current = copy.deepcopy(previous)
    current["config"]["llm"]["model"] = "replacement-reviewer"
    current["config"]["judges"] = [{"name": "new-judge"}]
    validate_source(previous, current)
    current["config"]["strategies"] = ["faq"]
    with pytest.raises(ValueError, match="生成配置"):
        validate_source(previous, current)
    current = copy.deepcopy(previous)
    current["task_sources"]["129"] = "changed"
    with pytest.raises(ValueError, match="task_sources"):
        validate_source(previous, current)


def test_unavailable_fact_reviewer_is_not_a_content_defect():
    product = fixture("product", CompetitionProduct)
    check = CompetitionAgents(FakeLLMProvider(), CompetitionConfig()).verify(
        product, product.original_copy
    )
    assert not check["passed"]
    assert check["review_unavailable"] is True


def fixture(name, model):
    return model.model_validate_json(
        (ROOT / f"examples/competition/{name}.json").read_text(encoding="utf-8")
    )


def test_intent_plan_is_grounded_in_all_sixteen_facts_and_rejects_holdout():
    product = fixture("product", CompetitionProduct)
    dataset = fixture("queries", QueryDataset)
    plan = intent_plan(product, [q for q in dataset.scenarios if q.split == "opt"])
    evidence = {f["id"]: f["text"] for role in plan["roles"] for f in role["evidence"]}
    assert evidence == {f.id: f.text for f in product.facts}
    assert all(set(role) >= {"who", "what", "why", "how"} for role in plan["roles"])
    assert not any(
        q.query in json.dumps(plan, ensure_ascii=False)
        for q in dataset.scenarios
        if q.split != "opt"
    )
    with pytest.raises(ValueError, match="val/test"):
        intent_plan(product, dataset.scenarios)


def test_paper_strategies_have_distinct_operations_but_no_fixed_score_bonus():
    assert set(RESEARCH_STRATEGIES) == {"faq", "fit", "structured"}
    briefs = {
        writing_brief(family, strategy)
        for family in ("gpt", "claude", "gemini", "deepseek", "qwen")
        for strategy in RESEARCH_STRATEGIES
    }
    assert len(briefs) == 15
    candidates = [
        Candidate(id="FAQ", text="费用问题与事实回答", strategy="faq"),
        Candidate(id="STRUCT", text="输入文件格式；单次时长；联网条件", strategy="structured"),
    ]
    scores = {"FAQ": {"mean_exposure": 2}, "STRUCT": {"mean_exposure": 20}}
    archive = strategy_archive(candidates, scores, "mean_exposure", ResearchConfig())
    assert archive["shortlist"][0] == "STRUCT"
    assert scores["FAQ"]["mean_exposure"] == 2


def test_archive_suppresses_copies_while_preserving_other_layouts():
    candidates = [
        Candidate(id="A", text="相同内容" * 30, strategy="faq"),
        Candidate(id="B", text="相同内容" * 30, strategy="fit"),
        Candidate(id="C", text="不同属性" * 30, strategy="structured"),
    ]
    scores = {cid: {"score": score} for cid, score in (("A", 30), ("B", 29), ("C", 10))}
    archive = strategy_archive(candidates, scores, "score", ResearchConfig(shortlist_size=3))
    assert archive["shortlist"] == ["A", "C"]
    assert len(archive["cells"]) == 3


def test_reflection_is_bounded_and_rescores_the_entire_changed_pool():
    candidates = [
        Candidate(id="D0", strategy="original", text="original"),
        Candidate(id="N1", strategy="faq", text="question answer"),
    ]
    evaluations, plans, saved = [], [], {}

    def evaluate(selection, round_index):
        evaluations.append([c.id for c in selection])
        return {
            c.id: {"score": index, "theme_exposure": {"budget": 1, "files": 9}}
            for index, c in enumerate(selection)
        }

    def refine(proposals):
        plans.extend(proposals)
        return [
            Candidate(id=p["id"], strategy="faq+" + p["operation"], text=p["id"] + " new")
            for p in proposals
        ]

    settings = ResearchConfig(
        refinement_rounds=2, refinements_per_round=1, shortlist_size=1, novelty_distance=0
    )
    result = search_strategies(candidates, settings, "score", evaluate, refine, saved.__setitem__)
    assert len(plans) == 2
    assert all(p["source_split"] == "opt" and p["weak_themes"][0] == "budget" for p in plans)
    assert evaluations == [["D0", "N1"], ["D0", "N1", "R1_01"], ["D0", "N1", "R1_01", "R2_01"]]
    assert len(result.candidates) == 4


def test_preview_and_official_objectives_cannot_be_confused():
    candidates = [
        Candidate(id="A", text="a", strategy="faq"),
        Candidate(id="B", text="b", strategy="structured"),
    ]
    scores = {
        "A": {"mean_exposure": 120, "mean_preview_score": 30},
        "B": {"mean_exposure": 90, "mean_preview_score": 90},
    }
    assert measured_best(candidates, scores, metric_key(ResearchConfig())).id == "A"
    assert (
        measured_best(
            candidates, scores, metric_key(ResearchConfig(selection_metric="website_preview"))
        ).id
        == "B"
    )
    with pytest.raises(ValidationError, match="practice"):
        CompetitionConfig(mode="online", research={"selection_metric": "website_preview"})


def test_parallel_evaluation_includes_every_configured_judge_and_repeat():
    product = fixture("product", CompetitionProduct)
    pool = fixture("pool", PublicPool)
    config = CompetitionConfig(repetitions=2, recommendation_limit=3)
    evaluators = [
        (
            name,
            RecommendationEvaluator(
                CompetitionAgents(DemoProvider(), config),
                product,
                pool,
                config,
                lambda row: None,
            ),
        )
        for name in ("judge_a", "judge_b")
    ]
    queries = fixture("queries", QueryDataset).scenarios[:2]
    candidate = Candidate(id="A", strategy="faq", text=product.original_copy)
    rows = evaluate_candidates(evaluators, [candidate], queries, shared=False, workers=4)["A"]
    assert len(rows) == 8
    assert {r["judge"] for r in rows} == {"judge_a", "judge_b"}
    assert {r["repeat"] for r in rows} == {0, 1}


@pytest.mark.parametrize("editorial_enabled", [False, True])
def test_research_pipeline_freezes_validation_choice_before_test_and_keeps_mock_original(
    tmp_path, editorial_enabled
):
    product = fixture("product", CompetitionProduct)
    queries = fixture("queries", QueryDataset)
    test_queries = {q.query for q in queries.scenarios if q.split == "test"}
    holdout = {q.query for q in queries.scenarios if q.split != "opt"}

    class Provider(DemoProvider):
        def generate_structured(self, **kwargs):
            payload = kwargs["user_payload"]
            if kwargs["response_model"] is Draft:
                serialized = json.dumps(payload, ensure_ascii=False)
                assert not any(query in serialized for query in holdout)
                self.calls.append({"response_model": "Draft", "user_payload": payload})
                suffix = {
                    "faq": "常见问题",
                    "fit": "使用条件",
                    "structured": "属性核对",
                    "synthesis": "综合介绍",
                }[payload["strategy"]]
                if payload.get("refinement"):
                    suffix += "与复核说明"
                return Draft(text=payload["original_copy"] + "\n\n" + suffix)
            if kwargs["response_model"] is Ranking and payload["query"] in test_queries:
                decision = json.loads((tmp_path / "decision.json").read_text(encoding="utf-8"))
                assert decision["source_split"] == "val"
            return super().generate_structured(**kwargs)

    config = CompetitionConfig(
        strategies=["faq", "fit", "structured"],
        workers=3,
        per_model_concurrency=3,
        judges=[ModelRoute(name="a"), ModelRoute(name="b")],
        research=ResearchConfig(enabled=True, novelty_distance=0),
        editorial={"enabled": editorial_enabled},
    )
    provider = Provider()
    report = CompetitionPipeline(config, provider).run(
        product,
        fixture("pool", PublicPool),
        tmp_path,
        queries,
    )
    assert report["candidate_id"] == "D0"
    assert report["source_split"] == "val"
    assert report["requested_refinements"] == 2
    assert (tmp_path / "research/archive_1.json").exists()
    assert (tmp_path / "research/intent_plan.json").exists()
    assert report["effect_validated"] is False
    if editorial_enabled:
        synthesis = json.loads((tmp_path / "research/synthesis.json").read_text(encoding="utf-8"))
        assert synthesis["status"] == "audited"
        assert len(synthesis["parents"]) == 3
        assert "C_COMBINED" in report["opt"]
        assert report["candidate_id"] != "C_COMBINED"
        assert (tmp_path / "research/archive_2.json").exists()
        plans = [c for c in provider.calls if c["response_model"] == "EditorialPlan"]
        assert len(plans) == 1
        assert set(plans[0]["user_payload"]) == {"facts", "original_copy", "strategies"}


@pytest.mark.parametrize("editorial_enabled", [False, True])
def test_feedback_runner_routes_all_judges_repeats_and_resumes_without_regeneration(
    tmp_path, monkeypatch, editorial_enabled
):
    spec = importlib.util.spec_from_file_location(
        "feedback_research_test", ROOT / "scripts/run_feedback_upgrade.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    for name in ("research.py", "strategies.py", "editorial.py"):
        source = tmp_path / "src/geo/competition" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes((ROOT / "src/geo/competition" / name).read_bytes())
    product = fixture("product", CompetitionProduct)
    dataset = fixture("queries", QueryDataset)
    query_path = tmp_path / "examples/competition/queries.json"
    query_path.parent.mkdir(parents=True)
    query_path.write_text(dataset.model_dump_json(), encoding="utf-8")
    data = tmp_path / "data/audio_package_20261201/target.json"
    data.parent.mkdir(parents=True)
    data.write_text(product.model_dump_json(), encoding="utf-8")
    previous = tmp_path / "outputs/audio_pair_GEO_20261201/129元_600分钟_GEO优化稿.txt"
    previous.parent.mkdir(parents=True)
    previous.write_text(product.original_copy, encoding="utf-8")
    feedback_path = tmp_path / "feedback.json"
    feedback_path.write_text(
        json.dumps(
            {
                "query_id": "budget_01",
                "products": {
                    "P01": {
                        "target_candidate_id": "own",
                        "gate": {"status": "allow"},
                        "metrics": {"retrieval_hit": 1},
                        "score": 50,
                        "answer": {
                            "recommendations": [
                                {"candidate_id": "own", "reason": "本题条件", "evidence": []},
                                {
                                    "candidate_id": "other",
                                    "reason": "费用条件",
                                    "evidence": [{"quote": "套餐价格79元。"}],
                                },
                            ]
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = CompetitionConfig.model_validate(
        {
            "llm": {"provider": "fake", "model": "mock", "max_total_calls": 1000},
            "mode": "practice",
            "strategies": ["faq", "fit", "structured"],
            "generators": [{"name": "writer", "family": "gpt", "model": "mock"}],
            "judges": [
                {"name": "judge_a", "model": "mock-a"},
                {"name": "judge_b", "model": "mock-b"},
            ],
            "repetitions": 2,
            "workers": 3,
            "per_model_concurrency": 3,
            "editorial": {"enabled": editorial_enabled},
            "research": {
                "enabled": True,
                "shortlist_size": 2,
                "refinement_rounds": 1,
                "refinements_per_round": 1,
                "selection_metric": "website_preview",
            },
        }
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(cfg.model_dump_json(), encoding="utf-8")

    class Provider(DemoProvider):
        def __init__(self):
            super().__init__()
            self.usage = {"calls": 0}
            self.usage_sink = None
            self.usage_lock = threading.RLock()
            self.timeout_seconds = 90
            self.max_retries = 1
            self.transport_retries = 0

        def generate_structured(self, **kwargs):
            with self.usage_lock:
                self.usage["calls"] += 1
                if self.usage_sink:
                    self.usage_sink(self.usage)
            if kwargs["response_model"] is Draft and kwargs["user_payload"].get("refinement"):
                self.calls.append(
                    {"response_model": "Draft", "user_payload": kwargs["user_payload"]}
                )
                return Draft(text=product.original_copy + "\n\n核对说明")
            return super().generate_structured(**kwargs)

    provider = Provider()
    monkeypatch.setattr(module, "build_llm_provider", lambda config: provider)
    output = tmp_path / "run"
    argv = [
        "run",
        "--config",
        str(cfg_path),
        "--feedback",
        str(feedback_path),
        "--output",
        str(output),
        "--task",
        "129",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    rows = [
        json.loads(line)
        for line in (output / "independent_129/observations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {r["judge"] for r in rows} == {"judge_a", "judge_b"}
    assert {r["repeat"] for r in rows} == {0, 1}
    assert (output / "independent_129/research/archive_1.json").exists()
    report = json.loads((output / "independent_129/report.json").read_text(encoding="utf-8"))
    assert report["evaluation_kind"] == "mock"
    assert report["effect_validated"] is False
    assert not (output / "independent_146").exists()
    if editorial_enabled:
        synthesis = json.loads(
            (output / "independent_129/research/synthesis.json").read_text(encoding="utf-8")
        )
        assert synthesis["status"] == "audited"
        assert len(synthesis["parents"]) == 3
    count = len(provider.calls)
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    module.main()
    assert len(provider.calls) == count
    previous.write_text(product.original_copy + "\n其他版本", encoding="utf-8")
    with pytest.raises(ValueError, match="恢复输入"):
        module.main()
    previous.write_text(product.original_copy, encoding="utf-8")
    changed = product.model_dump()
    changed["original_copy"] += "\n事实版本变化"
    data.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="恢复输入"):
        module.main()
    data.write_text(product.model_dump_json(), encoding="utf-8")
    source.write_text(source.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="恢复输入"):
        module.main()
