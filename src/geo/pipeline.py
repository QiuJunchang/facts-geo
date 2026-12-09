from __future__ import annotations

from pathlib import Path
from typing import Any

from geo import __version__
from geo.agents.controller import Controller
from geo.agents.editor import EditorAgent
from geo.agents.fact_analysis import FactAnalysisAgent
from geo.agents.intent_modeling import IntentModelingAgent
from geo.agents.verification import VerificationAgent
from geo.models import (
    AppConfig,
    Candidate,
    CheckResult,
    Decision,
    Fact,
    Intent,
    Observation,
    PreferenceRule,
    Product,
    QueryPlan,
    Split,
)
from geo.services.llm import BudgetExceeded, LLMProvider, build_llm_provider
from geo.services.platform import PlatformAdapter, build_platform_adapter
from geo.services.prompting import PromptLibrary
from geo.services.reporting import export_report
from geo.services.rules import load_rules, select_rules
from geo.services.storage import RunStorage


class GEOPipeline:
    def __init__(
        self,
        *,
        config: AppConfig,
        llm: LLMProvider | None = None,
        platform: PlatformAdapter | None = None,
        prompt_root: str | Path | None = None,
    ) -> None:
        self.config = config
        self.llm = llm or build_llm_provider(config)
        self.platform = platform or build_platform_adapter(config, self.llm)
        self.rules = load_rules(config.pipeline.rule_path)
        prompts = PromptLibrary(prompt_root or config.paths.prompt_root)
        self.fact_agent = FactAnalysisAgent(llm=self.llm, prompts=prompts, config=config)
        self.intent_agent = IntentModelingAgent(llm=self.llm, prompts=prompts, config=config)
        self.editor_agent = EditorAgent(llm=self.llm, prompts=prompts, config=config)
        self.verifier = VerificationAgent(llm=self.llm, prompts=prompts, config=config)
        self.controller = Controller(self.platform, config)

    def create_run(
        self,
        product: Product,
        *,
        run_root: str | Path | None = None,
        output: str | Path | None = None,
    ) -> RunStorage:
        common = {
            "product_id": product.product_id,
            "fact_version": product.fact_version,
            "config": self.config,
            "code_version": __version__,
        }
        storage = (
            RunStorage.create_at(output, **common)
            if output
            else RunStorage.create(run_root or self.config.paths.run_root, **common)
        )
        storage.write_json("inputs/product.json", product)
        storage.write_json("inputs/rules.json", self.rules)
        storage.write_json("inputs/config.json", self.config)
        storage.write_json(
            "inputs/fingerprints.json",
            {
                "product_sha256": storage.hash_value(product),
                "config_sha256": storage.hash_value(self.config),
                "rules_sha256": storage.hash_value(self.rules),
                "code_sha256": storage.hash_value(
                    {
                        str(p.relative_to(Path(__file__).parent)): p.read_text(encoding="utf-8")
                        for p in sorted(Path(__file__).parent.rglob("*.py"))
                    }
                ),
                "prompt_sha256": storage.hash_value(
                    {
                        p.name: p.read_text(encoding="utf-8")
                        for p in sorted(Path(self.config.paths.prompt_root).glob("*.md"))
                    }
                ),
                "context_sha256": getattr(self.platform, "context_hash", None),
            },
        )
        storage.update_manifest(stage="initialized")
        self._bind_usage(storage)
        return storage

    def _bind_usage(self, storage: RunStorage) -> None:
        if hasattr(self.llm, "usage"):
            if storage.path("evaluation/usage.json").exists():
                self.llm.usage.update(storage.read_json("evaluation/usage.json"))
            self.llm.usage_sink = lambda value: storage.write_json(
                "evaluation/usage.json", value, overwrite=True
            )

    def analyze(self, storage: RunStorage, product: Product) -> list[Fact]:
        facts = self.fact_agent.run(product)
        storage.write_json("analysis/facts.json", facts)
        storage.trace(
            stage="fact_analysis",
            agent="FactAnalysisAgent",
            status="completed",
            input_hash=storage.hash_value(product),
            output_path="analysis/facts.json",
            details={"facts": len(facts)},
        )
        storage.update_manifest(stage="fact_analysis")
        return facts

    def model_intents(
        self,
        storage: RunStorage,
        product: Product,
        facts: list[Fact],
    ) -> tuple[list[Intent], QueryPlan]:
        intents, plan = self.intent_agent.run(product, facts)
        if hasattr(self.intent_agent, "generation_attempts"):
            storage.write_json(
                "intents/generation_attempts.json", self.intent_agent.generation_attempts
            )
        storage.write_json("intents/intents.json", intents)
        storage.write_json("intents/query_plan.json", plan)
        storage.write_json(
            "inputs/query_snapshot.json",
            {
                "intents": [i.model_dump(mode="json") for i in intents],
                "plan": plan.model_dump(mode="json"),
            },
        )
        storage.write_json("inputs/facts_snapshot.json", facts)
        storage.trace(
            stage="intent_modeling",
            agent="IntentModelingAgent",
            status="completed",
            input_hash=storage.hash_value({"product": product, "facts": facts}),
            output_path="intents/intents.json",
            details={"intents": len(intents)},
        )
        storage.update_manifest(stage="intent_modeling")
        return intents, plan

    def generate(
        self,
        storage: RunStorage,
        product: Product,
        facts: list[Fact],
        intents: list[Intent],
    ) -> list[Candidate]:
        opt_intents = [i for i in intents if i.split == Split.OPT]
        rules = self._selected_rules(opt_intents)
        storage.write_json("analysis/selected_rules.json", rules)
        candidates = self.editor_agent.generate(product, facts, opt_intents, rules=rules)
        storage.write_json("candidates/candidates.json", candidates)
        storage.trace(
            stage="generation",
            agent="EditorAgent",
            status="completed",
            input_hash=storage.hash_value(
                {"product": product, "facts": facts, "intents": opt_intents, "rules": rules}
            ),
            output_path="candidates/candidates.json",
            details={"candidates": len(candidates)},
        )
        storage.update_manifest(stage="generation")
        return candidates

    def _selected_rules(self, opt_intents: list[Intent]) -> list[PreferenceRule]:
        if self.config.pipeline.method in {"original", "generic"}:
            return []
        return (
            self.rules
            if self.config.pipeline.method == "fixed_rules"
            else select_rules(self.rules, opt_intents)
        )

    def verify(
        self,
        storage: RunStorage,
        product: Product,
        facts: list[Fact],
        candidates: list[Candidate],
    ) -> tuple[list[Candidate], list[CheckResult]]:
        checks = [self.verifier.check(product, facts, item) for item in candidates]
        passed_ids = {item.candidate_id for item in checks if item.passed}
        passed = [item for item in candidates if item.id in passed_ids]
        storage.write_json("checks/results.json", checks)
        storage.write_json("checks/passed_candidates.json", passed)
        storage.trace(
            stage="verification",
            agent="VerificationAgent",
            status="completed",
            output_path="checks/results.json",
            details={"passed": len(passed), "failed": len(checks) - len(passed)},
        )
        storage.update_manifest(stage="verification")
        if not passed:
            raise ValueError("all candidates failed verification")
        return passed, checks

    def evaluate(
        self,
        storage: RunStorage,
        product: Product,
        candidates: list[Candidate],
        intents: list[Intent],
        plan: QueryPlan,
    ) -> tuple[dict[str, list[Observation]], dict[str, dict]]:
        if storage.path("observations/opt.jsonl").exists():
            raise FileExistsError("optimization observations already exist")
        observations, metrics = self.controller.evaluate(
            product_id=product.product_id,
            candidates=candidates,
            intents=intents,
            plan=plan,
            split=Split.OPT,
            facts=storage.read_models("analysis/facts.json", Fact),
        )
        self._write_observations(storage, observations, "observations/opt.jsonl")
        storage.write_json("evaluation/metrics.json", metrics)
        storage.trace(
            stage="evaluation",
            agent="Controller",
            status="completed",
            output_path="evaluation/metrics.json",
            details={"observations": sum(len(items) for items in observations.values())},
        )
        storage.update_manifest(stage="evaluation")
        return observations, metrics

    def select(
        self,
        storage: RunStorage,
        product: Product,
        candidates: list[Candidate],
        intents: list[Intent],
        plan: QueryPlan,
    ) -> Decision:
        if any(
            storage.path(p).exists()
            for p in ("final_decision.json", "observations/val.jsonl", "observations/test.jsonl")
        ):
            raise FileExistsError("held-out evaluation has already started; refusing to replay")
        metrics = storage.read_json("evaluation/metrics.json")
        if storage.path("evaluation/incumbent.json").exists():
            decision = storage.read_model("evaluation/incumbent.json", Decision)
        else:
            decision = self.controller.choose(product.product_id, candidates, metrics)
        selected = next(item for item in candidates if item.id == decision.candidate_id)
        facts = storage.read_models("analysis/facts.json", Fact)
        val_observations, val_metrics = self.controller.evaluate(
            product_id=product.product_id,
            candidates=[selected],
            intents=intents,
            plan=plan,
            split=Split.VAL,
            facts=facts,
        )
        self._write_observations(storage, val_observations, "observations/val.jsonl")
        storage.write_json("evaluation/val_metrics.json", val_metrics)
        test_observations, test_metrics = self.controller.evaluate(
            product_id=product.product_id,
            candidates=[selected],
            intents=intents,
            plan=plan,
            split=Split.TEST,
            unseal_test=True,
            facts=facts,
        )
        self._write_observations(storage, test_observations, "observations/test.jsonl")
        storage.write_json("evaluation/test_metrics.json", test_metrics)
        decision.evaluation_complete = True
        decision.metrics = {
            "optimization": metrics,
            "validation": val_metrics,
            "test": test_metrics,
        }
        storage.write_json("final_decision.json", decision)
        storage.trace(
            stage="selection",
            agent="Controller",
            status="completed",
            output_path="final_decision.json",
            details={"selected": decision.candidate_id},
        )
        storage.update_manifest(stage="completed", completed=True)
        storage.write_json(
            "evaluation/usage.json",
            getattr(
                self.llm, "usage", {"calls": len(getattr(self.llm, "calls", [])), "is_mock": True}
            ),
            overwrite=True,
        )
        export_report(storage)
        return decision

    def run(
        self,
        product: Product,
        *,
        run_root: str | Path | None = None,
        output: str | Path | None = None,
    ) -> tuple[RunStorage, Decision]:
        storage = self.create_run(product, run_root=run_root, output=output)
        facts = self.analyze(storage, product)
        intents, plan = self.model_intents(storage, product, facts)
        candidates = self.generate(storage, product, facts, intents)
        passed, _ = self.verify(storage, product, facts, candidates)
        self.evaluate(storage, product, passed, intents, plan)
        passed = self._iterate(storage, product, facts, intents, plan, passed)
        decision = self.select(storage, product, passed, intents, plan)
        return storage, decision

    def _iterate(
        self,
        storage: RunStorage,
        product: Product,
        facts: list[Fact],
        intents: list[Intent],
        plan: QueryPlan,
        passed: list[Candidate],
    ) -> list[Candidate]:
        metrics = storage.read_json("evaluation/metrics.json")
        best = self.controller.choose(product.product_id, passed, metrics).candidate_id
        incumbent = self.controller.choose(product.product_id, passed, metrics)
        stale = 0
        rules = self._selected_rules([i for i in intents if i.split == Split.OPT])
        for round_idx in range(2, self.config.pipeline.max_rounds + 1):
            if not metrics[best]["scoring_eligible"]:
                break
            parent = next(c for c in passed if c.id == best)
            try:
                proposals = self.editor_agent.generate(
                    product, facts, intents, rules=rules, parent=parent, round_idx=round_idx
                )
            except BudgetExceeded:
                storage.trace(stage="iteration", agent="Controller", status="budget_exhausted")
                break
            proposals = [c for c in proposals if c.id != "D0"]
            for index, candidate in enumerate(proposals, 1):
                candidate.id = f"R{round_idx}D{index}"
            checks = [self.verifier.check(product, facts, c) for c in proposals]
            valid = [c for c, check in zip(proposals, checks, strict=True) if check.passed]
            prefix = f"rounds/{round_idx}"
            storage.write_json(f"{prefix}/candidates.json", proposals)
            storage.write_json(f"{prefix}/checks.json", checks)
            # Preserve rejected proposals and their verdicts as well as accepted ones.
            all_candidates = storage.read_models("candidates/candidates.json", Candidate)
            storage.write_json(
                "candidates/candidates.json", all_candidates + proposals, overwrite=True
            )
            all_checks = storage.read_models("checks/results.json", CheckResult)
            storage.write_json("checks/results.json", all_checks + checks, overwrite=True)
            if not valid:
                break
            observations, measured = self.controller.evaluate(
                product_id=product.product_id,
                candidates=valid,
                intents=intents,
                plan=plan,
                split=Split.OPT,
                facts=facts,
            )
            self._write_observations(storage, observations, f"{prefix}/observations.jsonl")
            storage.write_json(f"{prefix}/metrics.json", measured)
            metrics.update(measured)
            decision = self.controller.choose(
                product.product_id, [parent, *valid], metrics, incumbent_id=best
            )
            # Cumulative group loss is always checked against the frozen original baseline.
            if (
                "D0" in metrics
                and decision.candidate_id != best
                and any(
                    metrics[decision.candidate_id]["clusters"][g]["joint_score"]
                    < value["joint_score"] - self.config.scoring.max_group_drop
                    for g, value in metrics["D0"]["clusters"].items()
                )
            ):
                decision = incumbent
            stale = stale + 1 if best == decision.candidate_id else 0
            best = decision.candidate_id
            incumbent = decision
            passed.extend(valid)
            storage.write_json("evaluation/metrics.json", metrics, overwrite=True)
            storage.write_json("checks/passed_candidates.json", passed, overwrite=True)
            storage.trace(
                stage="iteration",
                agent="Controller",
                status="completed",
                details={"round": round_idx, "selected": best, "stale": stale},
            )
            if stale >= self.config.pipeline.patience:
                break
        storage.write_json("evaluation/incumbent.json", incumbent)
        return passed

    def resume(self, storage: RunStorage, stage: str) -> Any:
        frozen_config = storage.read_model("inputs/config.json", AppConfig)
        if storage.hash_value(frozen_config) != storage.hash_value(self.config):
            raise ValueError("run config is frozen; use the original config for staged commands")
        self._bind_usage(storage)
        frozen_rules = storage.read_models("inputs/rules.json", PreferenceRule)
        self.rules = frozen_rules
        product = storage.read_model("inputs/product.json", Product)
        fingerprints = storage.read_json("inputs/fingerprints.json")
        if storage.hash_value(product) != fingerprints["product_sha256"]:
            raise ValueError("frozen product input was modified")
        if storage.hash_value(self.rules) != fingerprints["rules_sha256"]:
            raise ValueError("frozen rules were modified")
        if getattr(self.platform, "context_hash", None) != fingerprints["context_sha256"]:
            raise ValueError("frozen public comparison context was modified")
        if stage == "analyze":
            return self.analyze(storage, product)
        facts = storage.read_models("analysis/facts.json", Fact)
        if stage == "intents":
            return self.model_intents(storage, product, facts)
        intents = storage.read_models("intents/intents.json", Intent)
        plan = storage.read_model("intents/query_plan.json", QueryPlan)
        snapshot = storage.read_json("inputs/query_snapshot.json")
        current = {
            "intents": [i.model_dump(mode="json") for i in intents],
            "plan": plan.model_dump(mode="json"),
        }
        if storage.hash_value(snapshot) != storage.hash_value(current):
            raise ValueError("frozen queries or split plan were modified")
        if storage.hash_value(
            storage.read_json("inputs/facts_snapshot.json")
        ) != storage.hash_value(facts):
            raise ValueError("frozen fact ledger was modified")
        if stage == "generate":
            return self.generate(storage, product, facts, intents)
        if stage == "verify":
            candidates = storage.read_models("candidates/candidates.json", Candidate)
            return self.verify(storage, product, facts, candidates)
        if stage == "evaluate":
            candidates = storage.read_models("checks/passed_candidates.json", Candidate)
            return self.evaluate(storage, product, candidates, intents, plan)
        if stage == "select":
            candidates = storage.read_models("checks/passed_candidates.json", Candidate)
            return self.select(storage, product, candidates, intents, plan)
        raise ValueError(f"unknown stage: {stage}")

    @staticmethod
    def _write_observations(
        storage: RunStorage,
        observations: dict[str, list[Observation]],
        relative: str,
    ) -> None:
        if storage.path(relative).exists():
            raise FileExistsError(f"observation file already exists: {relative}")
        for items in observations.values():
            for item in items:
                storage.append_jsonl(relative, item)
                storage.write_json(
                    f"observations/raw/{item.intent_id}-{item.candidate_id}-{item.run}.json",
                    item,
                )
