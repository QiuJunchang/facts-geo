from __future__ import annotations

from geo.agents.editor import EditorAgent
from geo.agents.fact_analysis import FactAnalysisAgent
from geo.agents.intent_modeling import IntentModelingAgent
from geo.services.llm import FakeLLMProvider
from geo.services.prompting import PromptLibrary


def _fact_agent(app_config):
    return FactAnalysisAgent(
        llm=FakeLLMProvider(),
        prompts=PromptLibrary(app_config.paths.prompt_root),
        config=app_config,
    )


def _intent_agent(app_config):
    return IntentModelingAgent(
        llm=FakeLLMProvider(),
        prompts=PromptLibrary(app_config.paths.prompt_root),
        config=app_config,
    )


def test_fact_agent_only_returns_facts(meeting_product, app_config) -> None:
    facts = _fact_agent(app_config).run(meeting_product)
    assert isinstance(facts, list)
    assert len(facts) == 8
    assert not hasattr(facts[0], "query")


def test_intent_agent_builds_queries_from_facts(meeting_product, app_config) -> None:
    facts = _fact_agent(app_config).run(meeting_product)
    intents, plan = _intent_agent(app_config).run(meeting_product, facts)
    assert len(intents) >= 3
    assert {intent.split for intent in intents} == {"opt", "val", "test"}
    values = [*plan.opt, *plan.val, *plan.test]
    assert len(values) == len(set(values))
    known = {fact.id for fact in facts}
    assert all(set(intent.fact_ids).issubset(known) for intent in intents)


def test_editor_uses_separated_facts_and_intents(meeting_product, app_config) -> None:
    facts = _fact_agent(app_config).run(meeting_product)
    intents, _ = _intent_agent(app_config).run(meeting_product, facts)
    candidates = EditorAgent(
        llm=FakeLLMProvider(),
        prompts=PromptLibrary(app_config.paths.prompt_root),
        config=app_config,
    ).generate(meeting_product, facts, intents)
    assert len(candidates) == 5
    assert all("6 人" not in candidate.text for candidate in candidates)
    assert any(
        set(meeting_product.required_fact_ids).issubset(candidate.fact_ids)
        for candidate in candidates
    )
