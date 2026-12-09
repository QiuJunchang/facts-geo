from __future__ import annotations

from geo.models import Decision, Fact, Intent, QueryPlan
from geo.pipeline import GEOPipeline
from geo.services.llm import FakeLLMProvider
from geo.services.platform import MockPlatformAdapter
from geo.services.portfolio import add_run, audit_submission, expect_product


def _pipeline(app_config):
    return GEOPipeline(
        config=app_config,
        llm=FakeLLMProvider(),
        platform=MockPlatformAdapter(),
    )


def test_end_to_end_pipeline(meeting_product, app_config, tmp_path) -> None:
    storage, decision = _pipeline(app_config).run(meeting_product, output=tmp_path / "run")
    assert isinstance(decision, Decision)
    assert decision.evaluation_complete is True
    assert decision.candidate_id.startswith("D")
    assert (storage.run_dir / "analysis/facts.json").exists()
    assert (storage.run_dir / "intents/intents.json").exists()
    assert (storage.run_dir / "checks/results.json").exists()
    assert (storage.run_dir / "evaluation/test_metrics.json").exists()
    plan = storage.read_model("intents/query_plan.json", QueryPlan)
    assert plan.test_sealed is True


def test_staged_pipeline_keeps_roles_separate(meeting_product, app_config, tmp_path) -> None:
    pipeline = _pipeline(app_config)
    storage = pipeline.create_run(meeting_product, output=tmp_path / "staged")
    facts = pipeline.analyze(storage, meeting_product)
    assert facts and all(isinstance(item, Fact) for item in facts)
    intents, plan = pipeline.model_intents(storage, meeting_product, facts)
    assert intents and all(isinstance(item, Intent) for item in intents)
    assert plan.val


def test_run_directory_is_not_overwritten(meeting_product, app_config, tmp_path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep").write_text("keep", encoding="utf-8")
    try:
        _pipeline(app_config).create_run(meeting_product, output=target)
    except FileExistsError:
        pass
    else:
        raise AssertionError("expected FileExistsError")


def test_portfolio_audit_detects_missing_product(
    meeting_product,
    app_config,
    tmp_path,
) -> None:
    storage, _ = _pipeline(app_config).run(meeting_product, output=tmp_path / "meeting")
    portfolio = tmp_path / "outputs/portfolio.json"
    expect_product(portfolio, meeting_product.product_id)
    expect_product(portfolio, "missing_product")
    add_run(portfolio, storage.run_dir)
    issues = audit_submission(portfolio)
    assert any("missing_product" in issue for issue in issues)


def test_portfolio_exports_with_selected_copy(meeting_product, app_config, tmp_path) -> None:
    storage, _ = _pipeline(app_config).run(meeting_product, output=tmp_path / "complete")
    portfolio = tmp_path / "outputs/portfolio.json"
    expect_product(portfolio, meeting_product.product_id)
    added = add_run(portfolio, storage.run_dir)
    assert added.entries[0].text
    assert audit_submission(portfolio) == []


def test_run_artifacts_reference_known_facts(meeting_product, app_config, tmp_path) -> None:
    storage, _ = _pipeline(app_config).run(meeting_product, output=tmp_path / "facts")
    facts = storage.read_models("analysis/facts.json", Fact)
    candidates = storage.read_json("candidates/candidates.json")
    known = {fact.id for fact in facts}
    assert all(set(candidate["fact_ids"]).issubset(known) for candidate in candidates)
