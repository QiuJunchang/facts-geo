from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from geo.competition.agents import (
    CompetitionAgents,
    prompt,
    prompt_hashes,
    validate_neutral_queries,
)
from geo.competition.concurrency import bounded_map
from geo.competition.editorial import (
    angle_payload,
    prepare_editorial_plan,
    synthesis_parents,
    synthesize_candidate,
)
from geo.competition.evaluation import (
    RecommendationEvaluator,
    evaluate_candidates,
    metrics,
    select_candidate,
)
from geo.competition.feedback import preview_metrics
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    PublicPool,
    QueryDataset,
)
from geo.competition.research import intent_plan, measured_best, metric_key, search_strategies
from geo.competition.routing import ProviderRouter
from geo.competition.scoring import nonwhite
from geo.competition.strategies import writing_brief
from geo.services.llm import BudgetExceeded, LLMError, LLMProvider


def dump(path: Path, value) -> None:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def code_hashes() -> dict[str, str]:
    root = Path(__file__).parents[1]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
    }


class CompetitionPipeline:
    def __init__(self, config: CompetitionConfig, llm: LLMProvider, *, providers=None):
        self.config = config
        self.router = ProviderRouter(config, llm, overrides=providers)
        self.router.per_model_concurrency = config.per_model_concurrency
        self.llm = self.router.primary
        self.agents = CompetitionAgents(self.llm, config)

    def run(
        self,
        product: CompetitionProduct,
        pool: PublicPool,
        output: Path,
        queries: QueryDataset | None = None,
        reuse_from: Path | None = None,
    ) -> dict:
        if output.exists() and any(output.iterdir()):
            raise ValueError("运行目录非空，拒绝覆盖已有实验")
        output.mkdir(parents=True, exist_ok=True)

        def trace(event):
            with (output / "model_calls.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

        self.router.trace = trace
        manifest = {
            "framework": "competition-exposure-v3",
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "official_score": None,
            "effect_validated": False,
            "evaluation_kind": "mock" if self.config.llm.provider == "fake" else "local_proxy",
            "mode": self.config.mode,
            "synthetic_pool": pool.synthetic,
            "product_id": product.product_id,
            "prompt_hashes": prompt_hashes(),
            "code_hashes": code_hashes(),
        }
        dump(output / "manifest.json", manifest)
        for name, obj in (("product", product), ("pool", pool), ("config", self.config)):
            dump(output / "inputs" / f"{name}.json", obj)
            manifest[f"{name}_hash"] = fingerprint(obj.model_dump(mode="json"))
        if hasattr(self.llm, "usage_sink"):
            self.llm.usage_sink = lambda usage: dump(output / "usage.json", usage)
        try:
            reusable = {}
            if reuse_from:
                previous_product = CompetitionProduct.model_validate_json(
                    (reuse_from / "inputs/product.json").read_text(encoding="utf-8")
                )
                if previous_product != product:
                    raise ValueError("不能复用不同产品或事实版本的生成结果")
                for path in sorted((reuse_from / "attempts").glob("*.json")):
                    if path.stem.endswith("_check"):
                        continue
                    candidate = Candidate.model_validate_json(path.read_text(encoding="utf-8"))
                    reusable[candidate.id] = (candidate, path)
                manifest["reused_generation_source"] = str(reuse_from.resolve())
            # Validate ALL route models/credentials before spending on generation or review.
            manifest["resolved_models"] = self.router.preflight()
            # Attach the same durable global budget sink to every provider.
            for provider in self.router.providers.values():
                if hasattr(provider, "usage_sink"):
                    provider.usage_sink = lambda usage: dump(output / "usage.json", usage)
            # Input facts are immutable; no extraction, inference or competition-fact rewriting.
            dataset = queries if queries is not None else self.agents.intents()
            validate_neutral_queries(dataset)
            if any(
                product.product_id in q.query or product.name in q.query for q in dataset.scenarios
            ):
                raise ValueError("Query 包含目标产品名称/编号，不是中立需求")
            dump(output / "inputs" / "queries.json", dataset)
            manifest["queries_hash"] = fingerprint(dataset.model_dump(mode="json"))
            manifest["previously_exposed_queries"] = dataset.previously_exposed
            by_split = {
                split: [q for q in dataset.scenarios if q.split == split]
                for split in ("opt", "val", "test")
            }
            # Editor never receives the product object or any val/test fields.
            editor_context = {
                "facts": [f.model_dump() for f in product.facts],
                "original_copy": product.original_copy,
                "opt_scenarios": [{"query": q.query, "theme": q.theme} for q in by_split["opt"]],
            }
            if self.config.research.enabled:
                editor_context["intent_plan"] = intent_plan(product, by_split["opt"])
                dump(output / "research/intent_plan.json", editor_context["intent_plan"])
            editorial_plan = (
                prepare_editorial_plan(product, self.config, self.llm, output)
                if self.config.editorial.enabled
                else None
            )
            if editorial_plan is not None:
                editor_context["editorial_plan"] = editorial_plan.model_dump()
            legal = []
            baseline = Candidate(id="D0", strategy="original", text=product.original_copy)
            dump(output / "candidates" / "D0.json", baseline)
            check = (
                {
                    "passed": True,
                    "reference_only": True,
                    "note": "用户原文仅作评分对照，不作为可提交改写稿",
                }
                if self.config.research.original_reference_only
                else self.agents.verify(product, baseline.text)
            )
            dump(output / "checks" / "D0.json", check)
            if check["passed"]:
                legal.append(baseline)
            jobs = [
                (route, strategy)
                for route in (self.config.generators or [None])
                for strategy in self.config.strategies
            ]
            generation_errors = []
            generation_lock = threading.Lock()

            def record_generation_error(value):
                with generation_lock:
                    generation_errors.append(value)
                    dump(output / "generation_errors.json", generation_errors)

            def generate_initial(job):
                index, (route, strategy) = job
                feedback = None
                writer = self.router.get(route)
                for attempt in range(self.config.repair_attempts + 1):
                    payload = {
                        **editor_context,
                        "strategy": strategy,
                        **angle_payload(editorial_plan, strategy),
                    }
                    payload["writing_brief"] = writing_brief(
                        route.family if route else "", strategy
                    )
                    if feedback:
                        payload["repair"] = feedback
                    try:
                        replay = reusable.get(f"D{index}") if attempt == 0 else None
                        if replay:
                            saved, saved_path = replay
                            expected = (
                                route.name if route else "default",
                                strategy,
                                self.router.resolved_models.get(route.name, "mock")
                                if route
                                else self.config.llm.model,
                            )
                            if (saved.generator, saved.strategy, saved.model) != expected:
                                raise ValueError("复用候选的模型路由或策略不匹配")
                            draft = Draft(text=saved.text)
                            dump(
                                output / "reused_generations" / f"D{index}.json",
                                {
                                    "source": str(saved_path.resolve()),
                                    "source_hash": fingerprint(saved.model_dump()),
                                    "previous_candidate": saved.model_dump(),
                                },
                            )
                        else:
                            draft = writer.generate_structured(
                                system_prompt=prompt("editor"),
                                user_payload=payload,
                                response_model=Draft,
                                temperature=route.temperature if route else 0.7,
                                seed=self.config.split_seed + index,
                            )
                    except BudgetExceeded:
                        raise
                    except LLMError:
                        record_generation_error(
                            {
                                "candidate_id": f"D{index}",
                                "generator": route.name if route else "default",
                                "error": "LLMError",
                            }
                        )
                        break
                    candidate = Candidate(
                        id=f"D{index}",
                        strategy=strategy,
                        text=draft.text,
                        generator=route.name if route else "default",
                        family=route.family if route else "",
                        model=self.router.resolved_models.get(route.name, "mock")
                        if route
                        else self.config.llm.model,
                    )
                    dump(output / "attempts" / f"D{index}_{attempt}.json", candidate)
                    check = self.agents.verify(product, candidate.text)
                    dump(output / "attempts" / f"D{index}_{attempt}_check.json", check)
                    if check.get("review_unavailable"):
                        record_generation_error(
                            {"candidate_id": candidate.id, "error": "review_unavailable"}
                        )
                        break
                    if check["passed"]:
                        dump(output / "candidates" / f"D{index}.json", candidate)
                        dump(output / "checks" / f"D{index}.json", check)
                        legal.append(candidate)
                        break
                    feedback = {"previous_text": candidate.text, "check": check}

            bounded_map(generate_initial, list(enumerate(jobs, 1)), self.config.workers)
            legal.sort(key=lambda c: int(c.id[1:]))
            if not legal:
                raise ValueError("原文和所有候选均未通过本地审核，不能导出提交正文")
            # Keep all requested model outputs, but identical copies cannot crowd the tournament.
            hashes, unique, candidate_index = {}, [], []
            for candidate in legal:
                key = fingerprint("".join(candidate.text.split()))
                duplicate = hashes.get(key)
                candidate_index.append(
                    {
                        **candidate.model_dump(exclude={"text"}),
                        "text_hash": key,
                        "duplicate_of": duplicate,
                    }
                )
                if duplicate is None:
                    hashes[key] = candidate.id
                    unique.append(candidate)
            dump(output / "candidate_index.json", candidate_index)
            manifest["requested_candidates"] = len(jobs)
            manifest["legal_candidates_including_original"] = len(legal)
            manifest["unique_candidates_including_original"] = len(unique)
            legal = unique

            observation_lock = threading.Lock()
            observation_context = {"phase": "opt_0"}

            def sink(row):
                row["phase"] = observation_context["phase"]
                path = output / "observations.jsonl"
                with observation_lock:
                    with path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            judge_routes = self.config.judges or [None]
            evaluators = [
                (
                    route.name if route else "default",
                    RecommendationEvaluator(
                        CompetitionAgents(self.router.get(route), self.config),
                        product,
                        pool,
                        self.config,
                        sink,
                    ),
                )
                for route in judge_routes
            ]

            score_key = metric_key(self.config.research)

            def summarize(rows):
                result = metrics(rows)
                if self.config.research.enabled:
                    result.update(preview_metrics(rows))
                    if score_key == "mean_exposure":
                        result["theme_scores"] = result["theme_exposure"]
                return result

            def evaluate_opt(selection, round_index):
                observation_context["phase"] = f"opt_{round_index}"
                rows = evaluate_candidates(
                    evaluators,
                    selection,
                    by_split["opt"],
                    shared=self.config.selection_mode == "shared_pool",
                    workers=self.config.workers,
                )
                scores = {cid: summarize(values) for cid, values in rows.items()}
                if self.config.research.enabled:
                    dump(output / f"research/opt_scores_{round_index}.json", scores)
                return scores

            if self.config.research.enabled:
                parent_index = {c.id: c for c in legal}
                refinements = []

                def refine(plans):
                    def create(plan):
                        parent = parent_index[plan["parent_id"]]
                        route = next(
                            (r for r in self.config.generators if r.name == parent.generator), None
                        )
                        payload = {
                            **editor_context,
                            **angle_payload(editorial_plan, parent.strategy.split("+")[0]),
                            "strategy": parent.strategy.split("+")[0],
                            "writing_brief": writing_brief(
                                parent.family, parent.strategy.split("+")[0]
                            ),
                            "refinement": {**plan, "parent_text": parent.text},
                        }
                        try:
                            draft = self.router.get(route).generate_structured(
                                system_prompt=prompt("editor"),
                                user_payload=payload,
                                response_model=Draft,
                                temperature=route.temperature if route else 0.7,
                                seed=self.config.split_seed
                                + len(jobs)
                                + int(plan["id"].split("_")[1]),
                            )
                            candidate = Candidate(
                                id=plan["id"],
                                text=draft.text,
                                strategy=payload["strategy"] + "+" + plan["operation"],
                                generator=parent.generator,
                                family=parent.family,
                                model=parent.model,
                            )
                            dump(output / "attempts" / f"{candidate.id}.json", candidate)
                            check = self.agents.verify(product, candidate.text)
                            dump(output / "checks" / f"{candidate.id}.json", check)
                            if check["passed"]:
                                dump(output / "candidates" / f"{candidate.id}.json", candidate)
                                return candidate
                        except BudgetExceeded:
                            raise
                        except LLMError:
                            record_generation_error(
                                {"candidate_id": plan["id"], "error": "LLMError"}
                            )
                        return None

                    refinements.extend(plans)
                    additions = bounded_map(create, plans, self.config.workers)
                    for candidate in additions:
                        if candidate is not None:
                            parent_index[candidate.id] = candidate
                    return additions

                def combine(selection, scores):
                    parents = synthesis_parents(
                        selection, scores, score_key, self.config.editorial.synthesis_sources
                    )
                    candidate = synthesize_candidate(
                        parents=parents,
                        context=editor_context,
                        product=product,
                        config=self.config,
                        router=self.router,
                        verifier=self.agents,
                        output=output,
                    )
                    if candidate is not None:
                        parent_index[candidate.id] = candidate
                    return [candidate]

                searched = search_strategies(
                    legal,
                    self.config.research,
                    score_key,
                    evaluate_opt,
                    refine,
                    lambda name, value: dump(output / "research" / name, value),
                    combine=combine
                    if self.config.editorial.enabled and self.config.editorial.synthesis
                    else None,
                )
                legal, opt = searched.candidates, searched.scores
                dump(output / "research/lineage.json", refinements)
            else:
                opt = evaluate_opt(legal, 0)
            indexed_ids = {row["id"] for row in candidate_index}
            for candidate in legal:
                if candidate.id not in indexed_ids:
                    candidate_index.append(
                        {
                            **candidate.model_dump(exclude={"text"}),
                            "text_hash": fingerprint("".join(candidate.text.split())),
                            "duplicate_of": None,
                        }
                    )
            dump(output / "candidate_index.json", candidate_index)
            manifest["legal_candidates_including_original"] = len(candidate_index)
            manifest["unique_candidates_including_original"] = len(legal)
            dump(output / "metrics_opt.json", opt)
            dump(
                output / "leaderboard.json",
                [
                    {"candidate_id": cid, **summary}
                    for cid, summary in sorted(
                        opt.items(), key=lambda item: (-item[1]["mean_exposure"], item[0])
                    )
                ],
            )
            if self.config.research.enabled:
                ids = {"D0", *searched.archive["shortlist"]}
                finalists = [c for c in legal if c.id in ids]
                observation_context["phase"] = "validation"
                val_rows = evaluate_candidates(
                    evaluators,
                    finalists,
                    by_split["val"],
                    shared=False,
                    workers=self.config.workers,
                )
                val = {cid: summarize(rows) for cid, rows in val_rows.items()}
                if self.config.llm.provider == "fake":
                    selected, reason = select_candidate(finalists, val, self.config)
                else:
                    eligible = (
                        [c for c in finalists if c.id != "D0"]
                        if self.config.research.original_reference_only
                        else finalists
                    )
                    selected = measured_best(eligible, val, score_key)
                    reason = "highest_measured_validation_" + score_key
                source_split = "val"
                holdout = {"val": val}
                dump(output / "metrics_val.json", val)
            else:
                selected, reason = select_candidate(legal, opt, self.config)
                source_split = "opt"
                holdout = {}
            decision = {"candidate_id": selected.id, "reason": reason, "source_split": source_split}
            # Freeze after selection, before any test query.
            dump(output / "decision.json", decision)
            comparison = [selected] + [c for c in legal if c.id == "D0" and c.id != selected.id]
            for split in ("test",) if self.config.research.enabled else ("val", "test"):
                observation_context["phase"] = split
                rows = evaluate_candidates(
                    evaluators,
                    comparison,
                    by_split[split],
                    shared=False,
                    workers=self.config.workers,
                )
                holdout[split] = {cid: summarize(values) for cid, values in rows.items()}
                dump(output / f"metrics_{split}.json", holdout[split])
            (output / "final.txt").write_bytes(selected.text.encode("utf-8"))
            report = {
                **decision,
                "product_id": product.product_id,
                "evaluation_kind": manifest["evaluation_kind"],
                "mode": self.config.mode,
                "selection_mode": self.config.selection_mode,
                "requested_candidates": len(jobs),
                "research": self.config.research.model_dump(),
                "editorial": self.config.editorial.model_dump(),
                "requested_refinements": len(refinements) if self.config.research.enabled else 0,
                "legal_candidates_including_original": len(candidate_index),
                "unique_candidates_including_original": len(legal),
                "generation_errors": generation_errors,
                "judge_names": [name for name, _ in evaluators],
                "synthetic_pool": pool.synthetic,
                "previously_exposed_queries": dataset.previously_exposed,
                "nonwhite_chars": nonwhite(selected.text),
                "bytes": len(selected.text.encode("utf-8")),
                "opt": opt,
                "holdout": holdout,
                "official_online_score": None,
                "official_offline_score": None,
                "official_combined_score": None,
                "effect_validated": False,
                "limitations": [
                    "评分公式按赛规；查询、竞争池、检索和推荐模型仍是本地代理，不能推算官方成绩。",
                    "留出结果不回流选稿；公开参考问题不能视为独立未见测试。",
                    "两次内容审核是独立上下文请求，不保证同模型统计独立。",
                ],
            }
            dump(output / "report.json", report)
            (output / "report.md").write_text(
                f"# GEO 赛规框架运行报告\n\n选择：{selected.id}（{reason}）。\n\n"
                f"正文：{report['nonwhite_chars']} 个非空白字符，{report['bytes']} 字节。\n\n"
                f"评价性质：{manifest['evaluation_kind']}；模式：{self.config.mode}。官方成绩未测。\n\n"
                "|候选|Opt曝光分|最弱主题|检索率|推荐率|理由占比|\n|---|---:|---:|---:|---:|---:|\n"
                + "".join(
                    f"|{cid}|{m['mean_exposure']:.3f}|{m['worst_theme']:.3f}|{m['retrieval_rate']:.1%}|{m['recommendation_rate']:.1%}|{m['mean_reason_share']:.1%}|\n"
                    for cid, m in opt.items()
                )
                + "\n留出明细见 report.json；Mock不用于宣称提升，最终稿可通过显式产品映射打包。\n",
                encoding="utf-8",
            )
            manifest["status"] = "complete"
            return report
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error_type"] = type(exc).__name__
            raise
        finally:
            dump(
                output / "usage_by_route.json",
                {
                    name: {
                        "logical_calls": sum(e["route"] == name for e in self.router.events),
                        "network_calls": sum(
                            e["usage_delta"].get("calls", 0)
                            for e in self.router.events
                            if e["route"] == name
                        ),
                        "reported_tokens": sum(
                            e["usage_delta"].get("reported_tokens", 0)
                            for e in self.router.events
                            if e["route"] == name
                        ),
                    }
                    for name in sorted({e["route"] for e in self.router.events})
                },
            )
            if self.agents.intent_attempts:
                dump(output / "intent_attempts.json", self.agents.intent_attempts)
            if hasattr(self.llm, "usage"):
                dump(output / "usage.json", self.llm.usage)
            manifest["completed_at"] = datetime.now(UTC).isoformat()
            dump(output / "manifest.json", manifest)
