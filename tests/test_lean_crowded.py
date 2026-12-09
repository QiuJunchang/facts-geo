import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from geo.competition.crowded import RetrievalIndex, blocks, load_seeds, make_bank, swapped_index
from geo.competition.intent_inference import (
    SourceIntent,
    SyntheticNeeds,
    infer_and_generate,
    split_families,
)
from geo.competition.lean import LeanConfig, LeanPipeline, retrieval_brief
from geo.competition.lean_demo import LeanDemoProvider
from geo.competition.lean_fusion import LeanFusion
from geo.competition.market_context import load_market
from geo.competition.models import CompetitionProduct, Draft, Ranking
from geo.competition.pipeline import dump, fingerprint
from geo.competition.routing import ProviderRouter
from geo.models import AppConfig
from geo.services.llm import LLMError, build_llm_provider
from geo.services.yaml_compat import safe_load

ROOT = Path(__file__).parents[1]


@pytest.fixture
def sample(tmp_path):
    product = CompetitionProduct.model_validate_json(
        (ROOT / "examples/competition/product.json").read_text(encoding="utf-8")
    )
    text = product.original_copy
    check = {
        "passed": True,
        "fact_review": {
            "facts": [
                {
                    "fact_id": f.id,
                    "verdict": "supported",
                    "excerpts": [f.text],
                    "explanation": "fixture",
                }
                for f in product.facts
            ],
            "unsupported_claims": [],
        },
        "content_reviews": [{"allow": True, "issues": []}],
    }
    check_path = tmp_path / "check.json"
    dump(check_path, check)
    rows = []
    alternate = (
        "\n\n".join(reversed(blocks(text)))
        + "\n\n个人记录整理时，先规划要保留的内容，再逐项回听核对细节。\n\n文件交付之前，应当确认负责人需要的格式与尚需人工整理的部分。"
    )
    for i, body in enumerate([text, alternate]):
        path = tmp_path / f"seed{i}.txt"
        path.write_bytes(body.encode("utf-8"))
        rows.append(
            {
                "id": f"seed{i}",
                "text": path.name,
                "check": check_path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "check_sha256": hashlib.sha256(check_path.read_bytes()).hexdigest(),
            }
        )
    manifest = tmp_path / "seeds.json"
    dump(
        manifest,
        {"facts_hash": fingerprint([f.model_dump() for f in product.facts]), "seeds": rows},
    )
    config = LeanConfig.model_validate(
        safe_load((ROOT / "configs/competition_lean.yaml").read_text(encoding="utf-8"))
    )
    config.competition.llm.provider = "fake"
    config.crowded.sizes = [10, 20]
    config.crowded.ks = [2, 5]
    config.crowded.ranking_size = 20
    config.crowded.ranking_k = 3
    config.crowded.seeds = [17]
    return product, text, check, manifest, config


def test_three_families_and_strategies_are_explicit(sample):
    *_, config = sample
    assert len(config.competition.generators) * len(config.competition.strategies) == 9
    config.competition.generators[0].family = "qwen"
    with pytest.raises(ValidationError, match="GPT"):
        LeanConfig.model_validate(config.model_dump())


def test_route_protocol_change_clears_inherited_reasoning(sample, monkeypatch):
    *_, config = sample
    config.competition.llm.provider = "openai_compatible"
    monkeypatch.setenv(config.competition.llm.api_key_env, "test-only-key")
    primary = build_llm_provider(AppConfig(llm=config.competition.llm))
    router = ProviderRouter(config.competition, primary)
    router.preflight()
    assert router.get(config.competition.generators[0]).wire_api == "responses"
    assert router.get(config.competition.generators[0]).reasoning_effort == "low"
    for route in config.competition.generators[1:]:
        assert router.get(route).wire_api == "chat_completions"
        assert router.get(route).reasoning_effort is None


def test_source_only_inference_is_cached_and_queries_are_family_isolated(sample, tmp_path):
    product, text, check, _, _ = sample
    provider = LeanDemoProvider(text, check)
    summary, intent, data = infer_and_generate(product, provider, tmp_path / "raid_run")
    assert len(provider.calls) == 3
    assert set(provider.calls[0]["payload"]) == {"facts", "original_copy"}
    assert set(provider.calls[1]["payload"]) == {"facts", "original_copy", "summary"}
    assert Counter(q["split"] for q in data["queries"]) == {
        "opt": 18,
        "val": 6,
        "test": 6,
        "stress": 12,
    }
    for family in {q["group_id"] for q in data["queries"]}:
        assert len({q["split"] for q in data["queries"] if q["group_id"] == family}) == 1
    assert all(
        any(q["kind"] == "fit" and q["split"] == s for q in data["queries"])
        for s in ["opt", "val", "test"]
    )
    infer_and_generate(product, provider, tmp_path / "raid_run")
    assert len(provider.calls) == 3
    changed = product.model_copy(deep=True)
    changed.facts[0].text += " changed"
    with pytest.raises(ValueError, match="缓存"):
        infer_and_generate(changed, provider, tmp_path / "raid_run")


def test_invalid_role_or_fact_binding_is_rejected(sample):
    product, text, check, _, _ = sample
    provider = LeanDemoProvider(text, check)
    intent = provider.generate_structured(
        system_prompt="",
        user_payload={"facts": [f.model_dump() for f in product.facts]},
        response_model=SourceIntent,
        temperature=0,
    )
    needs = provider.generate_structured(
        system_prompt="", user_payload={}, response_model=SyntheticNeeds, temperature=0
    )
    needs.families[0].fact_ids = ["F99"]
    with pytest.raises(ValueError, match="事实"):
        split_families(needs, intent, product)
    needs.families[0].fact_ids = ["F01"]
    needs.families[0].role_id = "missing"
    with pytest.raises(ValueError, match="角色"):
        split_families(needs, intent, product)


def test_near_duplicate_families_cannot_be_spread_over_holdouts(sample):
    product, text, check, _, _ = sample
    provider = LeanDemoProvider(text, check)
    intent = provider.generate_structured(
        system_prompt="",
        user_payload={"facts": [f.model_dump() for f in product.facts]},
        response_model=SourceIntent,
        temperature=0,
    )
    needs = provider.generate_structured(
        system_prompt="", user_payload={}, response_model=SyntheticNeeds, temperature=0
    )
    for family in needs.families:
        family.queries = [
            "我需要将一份普通话会议音频转成文字并自行核对全部信息" + suffix
            for suffix in ["。", "？", "，请说明条件。"]
        ]
    with pytest.raises(ValueError, match="去重|整组"):
        split_families(needs, intent, product)


def test_pool_preserves_base_evidence_and_reports_effective_diversity(sample):
    product, _, check, manifest, _ = sample
    seeds = load_seeds(manifest, product)
    bank = make_bank(seeds, 200, 17)
    assert len(bank["documents"]) == 199
    assert bank["synthetic"] and not bank["independently_reviewed_documents"]
    assert len({d["text"] for d in bank["documents"]}) == 199
    assert bank["unique_lexical_vectors"] > 2
    for doc in bank["documents"]:
        assert all(e in doc["text"] for f in check["fact_review"]["facts"] for e in f["excerpts"])
    a, target = swapped_index(bank, "甲目标", 50)
    b, other = swapped_index(bank, "乙目标", 50)
    assert target == other and a.documents[:-1] == b.documents[:-1]
    assert a.documents[-1]["text"] != b.documents[-1]["text"]


def test_pool_rejects_changed_seed_or_failed_content_review(sample):
    product, _, check, manifest, _ = sample
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    path = manifest.parent / spec["seeds"][0]["text"]
    path.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="正文"):
        load_seeds(manifest, product)
    path.write_bytes(product.original_copy.encode("utf-8"))
    check["content_reviews"] = [{"allow": False, "issues": ["rejected"]}]
    check_path = manifest.parent / spec["seeds"][0]["check"]
    dump(check_path, check)
    for row in spec["seeds"]:
        row["check_sha256"] = hashlib.sha256(check_path.read_bytes()).hexdigest()
    dump(manifest, spec)
    with pytest.raises(ValueError, match="有效"):
        load_seeds(manifest, product)


def test_resolved_forbidden_model_is_rejected_before_network(sample, tmp_path, monkeypatch):
    product, _, _, manifest, config = sample
    config.competition.llm.provider = "openai_compatible"
    config.competition.generators[0].model_env = "GEO_TEST_RESOLVED_MODEL"
    monkeypatch.setenv("GEO_TEST_RESOLVED_MODEL", "qwen-example")
    monkeypatch.setenv(config.competition.llm.api_key_env, "test-only-key")
    provider = build_llm_provider(AppConfig(llm=config.competition.llm))
    with pytest.raises(ValueError, match="禁用"):
        LeanPipeline(config, provider).run(product, manifest, tmp_path / "forbidden")


def test_recommender_outage_is_not_a_zero_score(sample, tmp_path, monkeypatch):
    product, text, check, manifest, config = sample

    def target_first(self, query):
        values = [(len(self.documents) - 1, 2)] + [(i, 1) for i in range(len(self.documents) - 1)]
        return {method: values for method in ["bm25", "tfidf", "rrf"]}

    monkeypatch.setattr(RetrievalIndex, "rank_all", target_first)

    class Outage(LeanDemoProvider):
        def generate_structured(self, **kwargs):
            if kwargs["response_model"] is Ranking:
                raise LLMError("test outage")
            return super().generate_structured(**kwargs)

    output = tmp_path / "outage"
    with pytest.raises(LLMError):
        LeanPipeline(config, Outage(text, check)).run(product, manifest, output)
    assert not (output / "report.json").exists()
    assert not (output / "metrics_opt.json").exists()


def test_retrieval_aliases_do_not_add_unsupported_formats(sample):
    product, text, check, _, _ = sample
    provider = LeanDemoProvider(text, check)
    intent = provider.generate_structured(
        system_prompt="",
        user_payload={"facts": [f.model_dump() for f in product.facts]},
        response_model=SourceIntent,
        temperature=0,
    )
    product.facts[5].text = "可导出TXT，不支持导出SRT。"
    profile = retrieval_brief(product, intent)
    assert [r["literal"] for r in profile["conditional_terminology"]] == ["TXT"]


def test_full_wiring_hides_held_queries_and_author_metadata(sample, tmp_path):
    product, text, check, manifest, config = sample
    provider = LeanDemoProvider(text, check)
    output = tmp_path / "complete"
    report = LeanPipeline(config, provider).run(product, manifest, output)
    assert report["is_mock"] and report["requested_candidates"] == 9
    assert report["official_score"] is None and not report["effects_validated"]
    queries = json.loads((output / "raid/queries.json").read_text(encoding="utf-8"))["queries"]
    for call in provider.calls:
        if call["schema"] == "Draft":
            payload = json.dumps(call["payload"], ensure_ascii=False)
            assert not any(q["query"] in payload for q in queries)
        if call["schema"] == "Ranking":
            assert len(call["payload"]["documents"]) <= config.crowded.ranking_k
            assert all(set(d) == {"product_id", "text"} for d in call["payload"]["documents"])


def test_target_not_retrieved_skips_agent_instead_of_forcing_it_in(sample, tmp_path, monkeypatch):
    product, text, check, manifest, config = sample

    def target_last(self, query):
        values = [(i, 1) for i in range(len(self.documents) - 1)] + [(len(self.documents) - 1, 0)]
        return {method: values for method in ["bm25", "tfidf", "rrf"]}

    monkeypatch.setattr(RetrievalIndex, "rank_all", target_last)
    provider = LeanDemoProvider(text, check)
    report = LeanPipeline(config, provider).run(product, manifest, tmp_path / "miss")
    assert not any(c["schema"] == "Ranking" for c in provider.calls)
    assert all(m["retrieval_rate"] == 0 and m["exposure"] == 0 for m in report["test"].values())


def test_fusion_adds_one_source_only_candidate_and_does_not_force_tie_winner(
    sample, tmp_path, monkeypatch
):
    product, text, check, manifest, config = sample

    def target_last(self, query):
        values = [(i, 1) for i in range(len(self.documents) - 1)] + [(len(self.documents) - 1, 0)]
        return {method: values for method in ["bm25", "tfidf", "rrf"]}

    monkeypatch.setattr(RetrievalIndex, "rank_all", target_last)
    source = tmp_path / "base"
    base = LeanPipeline(config, LeanDemoProvider(text, check)).run(product, manifest, source)
    provider = LeanDemoProvider(text, check)
    output = tmp_path / "fusion"
    report = LeanFusion(config, provider).run(source, output)
    assert report["fusion_passed"] and report["selected"] == base["selected"]
    drafts = [c for c in provider.calls if c["schema"] == "Draft"]
    assert len(drafts) == 1
    payload = drafts[0]["payload"]
    assert {s["strategy"] for s in payload["sources"]} == {"faq", "fit", "structured"}
    queries = json.loads((source / "raid/queries.json").read_text(encoding="utf-8"))["queries"]
    assert not any(q["query"] in json.dumps(payload, ensure_ascii=False) for q in queries)
    assert "val" not in payload and "test" not in payload
    # All work is checkpointed: a replay must not call the provider again.
    provider.calls.clear()
    assert LeanFusion(config, provider).run(source, output)["selected"] == base["selected"]
    assert provider.calls == []


def test_fusion_audit_failure_retains_existing_winner(sample, tmp_path):
    product, text, check, manifest, config = sample
    source = tmp_path / "base"
    base = LeanPipeline(config, LeanDemoProvider(text, check)).run(product, manifest, source)

    class BadFusion(LeanDemoProvider):
        def generate_structured(self, **kwargs):
            if kwargs["response_model"] is Draft:
                return Draft(text="too short")
            return super().generate_structured(**kwargs)

    output = tmp_path / "fusion"
    report = LeanFusion(config, BadFusion(text, check)).run(source, output)
    assert not report["fusion_passed"] and report["selected"] == base["selected"]
    assert (output / "final.txt").read_bytes() == (source / "final.txt").read_bytes()


def test_mixed_market_never_combines_fragments_from_different_products(sample):
    product, _, _, manifest, _ = sample
    seeds = load_seeds(manifest, product)
    mixed = []
    for group in ["A", "B"]:
        for seed in seeds:
            copy = dict(seed)
            copy["id"] = group + seed["id"]
            copy["facts_hash"] = group
            copy["text"] = group + "_ONLY\n\n" + seed["text"]
            copy["blocks"] = blocks(copy["text"])
            mixed.append(copy)
    bank = make_bank(mixed, size=20)
    for doc in bank["documents"]:
        assert not ("A_ONLY" in doc["text"] and "B_ONLY" in doc["text"])
        if doc["fragment_seed"]:
            assert doc["base_seed"][0] == doc["fragment_seed"][0]


def test_companion_stays_in_every_pool_when_only_target_is_swapped(sample):
    product, text, _, manifest, _ = sample
    bank = make_bank(load_seeds(manifest, product), size=20)
    bank["companions"] = [{"product_id": "own_fixed", "text": "fixed owned document"}]
    for size in [10, 20]:
        first, tid = swapped_index(bank, text, size)
        second, tid2 = swapped_index(bank, text + "\nchanged target", size)
        assert len(first.documents) == size and tid == tid2
        assert first.documents[:-1] == second.documents[:-1]
        assert first.documents[-2] == bank["companions"][0]


def test_market_queries_are_group_held_out_and_team_exposure_is_additive(
    sample, tmp_path, monkeypatch
):
    product, text, check, manifest, config = sample
    qfolder = tmp_path / "queries"
    _, _, dataset = infer_and_generate(product, LeanDemoProvider(text, check), qfolder)
    dataset["official_queries"] = False
    for q in dataset["queries"]:
        q["query"] = "共同市场需求：" + q["query"]
    market = tmp_path / "market.json"
    product_path = tmp_path / "product.json"
    dump(product_path, product)
    spec = {
        "dataset": dataset,
        "background_products": [
            {
                "product": str(product_path),
                "seeds": str(manifest),
                "background_ids": ["seed0", "seed1"],
                "owned_ids": ["seed0"],
            }
        ],
    }
    dump(market, spec)
    assert len(load_market(market)[2]) == 1

    def target_and_companion_first(self, query):
        last = len(self.documents) - 1
        values = [(last, 3), (last - 1, 2)] + [(i, 1) for i in range(last - 1)]
        return {method: values for method in ["bm25", "tfidf", "rrf"]}

    monkeypatch.setattr(RetrievalIndex, "rank_all", target_and_companion_first)
    output = tmp_path / "shared"
    provider = LeanDemoProvider(text, check)
    report = LeanPipeline(config, provider).run(product, manifest, output, market_path=market)
    assert report["shared_market_queries"]
    assert all(m["team_exposure"] > m["exposure"] for m in report["val"].values())
    for call in provider.calls:
        if call["schema"] == "Draft":
            assert "共同市场需求" not in json.dumps(call["payload"], ensure_ascii=False)

    def companion_first_target_last(self, query):
        last = len(self.documents) - 1
        values = [(last - 1, 2)] + [(i, 1) for i in range(last - 1)] + [(last, 0)]
        return {method: values for method in ["bm25", "tfidf", "rrf"]}

    monkeypatch.setattr(RetrievalIndex, "rank_all", companion_first_target_last)
    provider = LeanDemoProvider(text, check)
    report = LeanPipeline(config, provider).run(
        product, manifest, tmp_path / "only_companion", market_path=market
    )
    assert any(c["schema"] == "Ranking" for c in provider.calls)
    assert all(
        m["retrieval_rate"] == 0 and m["exposure"] == 0 and m["team_exposure"] > 0
        for m in report["val"].values()
    )
    first_group = dataset["queries"][0]["group_id"]
    other = next(q for q in dataset["queries"] if q["group_id"] == first_group)
    other["split"] = "test" if other["split"] != "test" else "opt"
    dump(market, spec)
    with pytest.raises(ValueError):
        load_market(market)
