from __future__ import annotations

import json

import pytest

from geo.agents.editor import EditorAgent
from geo.agents.intent_modeling import IntentModelingAgent
from geo.models import Candidate, CandidateList, Intent, Split
from geo.pipeline import GEOPipeline
from geo.services.document import load_document
from geo.services.llm import FakeLLMProvider
from geo.services.prompting import PromptLibrary
from geo.services.rules import load_rules


def test_editor_payload_excludes_all_heldout_paths(meeting_product, app_config):
    pipeline = GEOPipeline(config=app_config)
    facts = pipeline.fact_agent.run(meeting_product)
    intents, plan = pipeline.intent_agent.run(meeting_product, facts)
    fake = FakeLLMProvider(
        {
            CandidateList: {
                "candidates": [
                    Candidate(
                        id="D0", text=meeting_product.original_copy, fact_ids=[f.id for f in facts]
                    ).model_dump()
                ]
            }
        }
    )
    config = app_config.model_copy(deep=True)
    config.llm.provider = "openai_compatible"
    agent = EditorAgent(llm=fake, prompts=PromptLibrary(config.paths.prompt_root), config=config)
    candidates = agent.generate(meeting_product, facts, intents)
    payload = fake.calls[0]["user_payload"]
    assert "public_needs" not in payload["product"]
    assert "facts_text" not in payload["product"]
    assert {i["id"] for i in payload["intents"]} == set(plan.opt)
    serialized = json.dumps(payload, ensure_ascii=False)
    assert all(i.query not in serialized for i in intents if i.split != Split.OPT)
    assert candidates[0].id == "D0"
    assert len({c.id for c in candidates}) == len(candidates)


def test_paraphrases_group_before_split():
    intents = [
        Intent(id="a", query="多人会议怎么转录"),
        Intent(id="b", query="多人如何转写"),
        Intent(id="c", query="免费版时间限制"),
        Intent(id="d", query="支持导出什么格式"),
    ]
    grouped = IntentModelingAgent._group_queries(intents)
    split = IntentModelingAgent._assign_splits(grouped, 42)
    assert len({i.split for i in split}) == 3
    groups = {}
    for i in split:
        groups.setdefault(i.group_id, set()).add(i.split)
    assert all(len(values) == 1 for values in groups.values())


def test_too_few_independent_groups_fail_clearly():
    intents = [
        Intent(id="a", query="一样", group_id="g"),
        Intent(id="b", query="相同", group_id="g"),
    ]
    with pytest.raises(ValueError, match="three distinct"):
        IntentModelingAgent._assign_splits(intents, 42)


@pytest.mark.parametrize(
    "mutation,issue",
    [
        (lambda t: t + "\n支持离线实时转写。", "unsupported_claim"),
        (lambda t: t.replace("20 小时云端存储", "30 小时云端存储"), "number_binding_changed"),
        (lambda t: t.replace("付费版提供", "提供"), "unsupported_claim"),
    ],
)
def test_fact_binding_and_unsupported_claims(meeting_product, app_config, mutation, issue):
    pipeline = GEOPipeline(config=app_config)
    facts = pipeline.fact_agent.run(meeting_product)
    result = pipeline.verifier.check(
        meeting_product,
        facts,
        Candidate(
            id="D1", text=mutation(meeting_product.original_copy), fact_ids=[f.id for f in facts]
        ),
    )
    assert not result.passed
    assert issue in {i.type for i in result.issues}


def test_negation_removal_is_not_substring_support():
    from geo.services.evidence import supported

    assert not supported("提供桌面客户端", ["不提供桌面客户端"])
    assert not supported("提供云存储", ["付费版提供云存储"])


def test_heldout_not_replayed_after_completion(meeting_product, app_config, tmp_path):
    pipeline = GEOPipeline(config=app_config)
    storage, _ = pipeline.run(meeting_product, output=tmp_path / "run")
    with pytest.raises(FileExistsError, match="already started"):
        pipeline.resume(storage, "select")


def test_staged_runs_reject_query_or_config_changes(meeting_product, app_config, tmp_path):
    pipeline = GEOPipeline(config=app_config)
    storage = pipeline.create_run(meeting_product, output=tmp_path / "run")
    facts = pipeline.analyze(storage, meeting_product)
    intents, _ = pipeline.model_intents(storage, meeting_product, facts)
    intents[0].query = "changed heldout demand"
    storage.write_json("intents/intents.json", intents, overwrite=True)
    with pytest.raises(ValueError, match="frozen queries"):
        pipeline.resume(storage, "generate")
    pipeline.config.scoring.reason_weight = 0.7
    with pytest.raises(ValueError, match="config is frozen"):
        pipeline.resume(storage, "generate")


def test_markdown_complete_run_and_original_citations_preserved(app_config, tmp_path):
    source = tmp_path / "intro.md"
    source.write_text(
        "# RAG 简介\n\nRAG 使用检索结果辅助生成。\n\n参考：https://example.org/rag\n",
        encoding="utf-8",
    )
    product = load_document(source)
    storage, decision = GEOPipeline(config=app_config).run(product, output=tmp_path / "run")
    assert decision.candidate_id == "D0"
    assert storage.path("final_document.md").read_text(encoding="utf-8") == product.original_copy
    assert storage.path("changes.diff").read_text(encoding="utf-8") == ""
    assert storage.read_json("report.json")["heldout_used_for_selection"] is False


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\xff"])
def test_bad_document_input_is_rejected(content, tmp_path):
    source = tmp_path / "bad.txt"
    source.write_bytes(content)
    with pytest.raises(ValueError):
        load_document(source)


def test_rule_import_preserves_provenance_and_unknown_fields(tmp_path):
    source = tmp_path / "rules.json"
    source.write_text(
        json.dumps(
            {
                "filtered_rules": [
                    {"rule_id": "r", "instruction": "use evidence", "engine": "public-example"}
                ]
            }
        ),
        encoding="utf-8",
    )
    rule = load_rules(str(source))[0]
    assert rule.source_reference == str(source.resolve())
    assert rule.metadata["engine"] == "public-example"
