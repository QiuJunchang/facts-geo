"""Independent tasks: generate 5x3, shortlist on opt, select on fixed-pool val, test once."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from pathlib import Path

from geo.competition.agents import CompetitionAgents, prompt, prompt_hashes
from geo.competition.concurrency import bounded_map
from geo.competition.draft_reuse import failed_writer, load_drafts, validate_source
from geo.competition.editorial import (
    angle_payload,
    prepare_editorial_plan,
    synthesis_parents,
    synthesize_candidate,
)
from geo.competition.evaluation import RecommendationEvaluator
from geo.competition.feedback import (
    analyze_website_feedback,
    choose_validation,
    feedback_fragment_pool,
    feedback_queries,
    preview_metrics,
)
from geo.competition.models import (
    THEMES,
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    QueryDataset,
)
from geo.competition.pipeline import dump, fingerprint
from geo.competition.research import intent_plan, search_strategies
from geo.competition.routing import ProviderRouter
from geo.competition.strategies import writing_brief
from geo.competition.validation import hard_issues
from geo.models import AppConfig
from geo.services.llm import BudgetExceeded, LLMError, build_llm_provider
from geo.services.yaml_compat import safe_load

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def event(**value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--task", choices=("129", "146"), help="单独运行一道旧练习题；省略则依次运行两题"
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--reuse-drafts-from", type=Path)
    parser.add_argument(
        "--previous-copy", type=Path, help="最近一版TXT，只允许与单题--task同时使用"
    )
    parser.add_argument("--per-model", type=int)
    parser.add_argument("--request-timeout", type=float)
    parser.add_argument("--request-retries", type=int, default=0)
    args = parser.parse_args()
    if args.previous_copy is not None and args.task is None:
        parser.error("previous-copy只允许与单题--task同时使用，避免混入另一题")
    if args.request_timeout is not None and args.request_timeout <= 0:
        parser.error("request-timeout must be positive")
    if args.request_retries is not None and args.request_retries < 0:
        parser.error("request-retries cannot be negative")
    output = args.output
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("非空输出目录需显式--resume")
    cfg = CompetitionConfig.model_validate(safe_load(args.config.read_text(encoding="utf-8")))
    args.workers = cfg.workers if args.workers is None else args.workers
    args.per_model = cfg.per_model_concurrency if args.per_model is None else args.per_model
    if not 1 <= args.workers <= 10 or not 1 <= args.per_model <= args.workers:
        parser.error("需满足 1 <= per-model <= workers <= 10")
    feedback = read(args.feedback)
    diagnosis = analyze_website_feedback(feedback)
    queries = feedback_queries(
        QueryDataset.model_validate(read(ROOT / "examples/competition/queries.json"))
    )
    pool = feedback_fragment_pool(feedback)
    task_specs = [
        ("129", "audio_package_20261201", "129元_600分钟_GEO优化稿.txt"),
        ("146", "audio_package_146_20261201", "146元_720分钟_GEO优化稿.txt"),
    ]
    task_specs = [row for row in task_specs if args.task is None or row[0] == args.task]
    task_sources = {}
    for label, data_dir, old_file in task_specs:
        previous_path = args.previous_copy or ROOT / "outputs/audio_pair_GEO_20261201" / old_file
        task_sources[label] = {
            "product": read(ROOT / "data" / data_dir / "target.json"),
            "previous_copy": previous_path.read_text(encoding="utf-8"),
            "previous_path": str(previous_path.resolve()),
        }
    inputs = {
        "config": cfg.model_dump(mode="json"),
        "feedback_diagnosis": diagnosis,
        "queries": queries.model_dump(),
        "pool": pool.model_dump(),
        "prompts": prompt_hashes(),
        "task_selection": args.task,
        "task_sources": task_sources,
    }
    if cfg.research.enabled:
        inputs["research_code"] = {
            name: fingerprint((ROOT / "src/geo/competition" / name).read_text(encoding="utf-8"))
            for name in ("research.py", "strategies.py", "editorial.py")
        }
    if args.reuse_drafts_from is not None:
        previous_inputs = read(args.reuse_drafts_from / "inputs.json")
        validate_source(previous_inputs, inputs)
        inputs["draft_reuse"] = {
            "source": str(args.reuse_drafts_from.resolve()),
            "input_hash": read(args.reuse_drafts_from / "input_hash.json"),
            "verdicts_and_scores_reused": False,
        }
    signature = fingerprint(inputs)
    if (output / "input_hash.json").exists() and read(output / "input_hash.json")[
        "hash"
    ] != signature:
        raise ValueError("恢复输入、配置或Prompt与快照不同")
    dump(output / "input_hash.json", {"hash": signature})
    dump(output / "inputs.json", inputs)
    provider = build_llm_provider(AppConfig(llm=cfg.llm))
    if (output / "usage.json").exists():
        provider.usage.update(read(output / "usage.json"))
    elif args.reuse_drafts_from is not None:
        provider.usage.update(read(args.reuse_drafts_from / "usage.json"))
    provider.usage_sink = lambda usage: dump(output / "usage.json", usage)
    router = ProviderRouter(cfg, provider)
    router.per_model_concurrency = args.per_model
    router.preflight()
    for tracked in [router.primary, *router.providers.values()]:
        if args.request_timeout is not None:
            tracked.provider.timeout_seconds = args.request_timeout
        if args.request_retries is not None:
            tracked.provider.transport_retries = args.request_retries
    router.set_usage_sink(provider.usage_sink)
    dump(
        output / "execution.json",
        {
            "workers": args.workers,
            "per_model": args.per_model,
            "independent_products": True,
            "resume": args.resume,
            "request_timeout": provider.timeout_seconds,
            "transport_retries": provider.transport_retries,
            "format_retries": provider.max_retries,
        },
    )

    def trace(row):
        with (output / "model_calls.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        event(
            event="model_complete",
            route=row["route"],
            schema=row["response_schema"],
            status=row["status"],
            calls=provider.usage["calls"],
        )

    router.trace = trace
    verifier = CompetitionAgents(router.primary, cfg)
    judges = {
        route.name if route else "default": CompetitionAgents(router.get(route), cfg)
        for route in (cfg.judges or [None])
    }
    splits = {
        split: [q for q in queries.scenarios if q.split == split]
        for split in ("opt", "val", "test")
    }
    coarse_queries = [
        next(
            q for q in splits["opt"] if q.theme == theme and (theme != THEMES[0] or q.id == "Q1_1")
        )
        for theme in THEMES
    ]
    completed = {}
    for label, _data_dir, _old_file in task_specs:
        task = output / f"independent_{label}"
        raw = task_sources[label]["product"]
        product = CompetitionProduct(
            product_id="local_" + hashlib.sha256(label.encode()).hexdigest()[:16],
            name=f"会议录音转写{label}元版",
            facts=[{"id": f["id"], "text": f["text"]} for f in raw["facts"]],
            original_copy=raw["original_copy"],
            source=f"用户提供的{label}元版独立题；无跨题组合选择",
        )
        dump(task / "inputs/product.json", product)
        dump(task / "inputs/pool.json", pool)
        dump(task / "inputs/queries.json", queries)
        reusable = (
            load_drafts(args.reuse_drafts_from, label, product, cfg)
            if args.reuse_drafts_from
            else {}
        )
        baselines = [
            Candidate(id="B0", text=product.original_copy, strategy="original"),
            Candidate(
                id="B1",
                text=task_sources[label]["previous_copy"],
                strategy="previous",
            ),
        ]
        candidates = []
        event(event="task_start", product=label)
        payload_base = {
            "facts": [f.model_dump() for f in product.facts],
            "original_copy": product.original_copy,
            "opt_scenarios": [{"theme": q.theme, "query": q.query} for q in splits["opt"]],
            "diagnosis": diagnosis["interpretation"],
        }
        if cfg.research.enabled:
            payload_base["intent_plan"] = intent_plan(product, splits["opt"])
            dump(task / "research/intent_plan.json", payload_base["intent_plan"])
        editorial_plan = (
            prepare_editorial_plan(product, cfg, router.primary, task)
            if cfg.editorial.enabled
            else None
        )
        if editorial_plan is not None:
            payload_base["editorial_plan"] = editorial_plan.model_dump()

        def generate_one(
            job,
            task=task,
            product=product,
            payload_base=payload_base,
            editorial_plan=editorial_plan,
            label=label,
            reusable=reusable,
        ):
            index, route, strategy, refinement = job
            cid = f"N{index:02d}"
            passed = task / "checks" / f"{cid}.json"
            saved = task / "candidates" / f"{cid}.json"
            if passed.exists():
                if read(passed)["passed"]:
                    return Candidate.model_validate(read(saved))
                return None
            writer = router.get(route)
            if args.reuse_drafts_from and cid not in reusable:
                error = failed_writer(args.reuse_drafts_from, label, cid)
                if error:
                    dump(
                        passed,
                        {
                            "passed": False,
                            "hard_issues": ["上次同一生成路由超时，本轮不重复消费"],
                            "request_error": error,
                            "source": str(args.reuse_drafts_from),
                        },
                    )
                    return None
            repair = None
            for attempt in range(cfg.repair_attempts + 1):
                attempt_file = task / "attempts" / f"{cid}_{attempt}.json"
                error_file = task / "errors" / f"{cid}_{attempt}.json"
                if error_file.exists():
                    # A provider already exhausted its request retries. This is not a
                    # content defect that can be repaired by generating another draft.
                    dump(
                        passed,
                        {
                            "passed": False,
                            "hard_issues": ["模型请求未形成有效稿件"],
                            "request_error": read(error_file),
                        },
                    )
                    return None
                try:
                    if attempt_file.exists():
                        candidate = Candidate.model_validate(read(attempt_file))
                    elif attempt == 0 and cid in reusable:
                        candidate, reused_path = reusable[cid]
                        dump(attempt_file, candidate)
                        dump(
                            task / "reused_drafts" / f"{cid}.json",
                            {
                                "source": str(reused_path.resolve()),
                                "candidate_hash": fingerprint(candidate.model_dump()),
                                "verdict_reused": False,
                            },
                        )
                    else:
                        result = writer.generate_structured(
                            system_prompt=prompt("feedback_editor")
                            + (
                                "\n控制器要求：针对repair中指出的问题修正完整正文，保持全部事实，不复制错误句。"
                                if repair
                                else ""
                            ),
                            user_payload={
                                **payload_base,
                                "strategy": strategy,
                                **angle_payload(editorial_plan, strategy),
                                "writing_brief": writing_brief(
                                    route.family if route else "", strategy
                                ),
                                "repair": repair,
                                **({"refinement": refinement} if refinement else {}),
                            },
                            response_model=Draft,
                            temperature=route.temperature if route else 0.7,
                            seed=cfg.split_seed + index,
                        )
                        candidate = Candidate(
                            id=cid,
                            text=result.text,
                            strategy=strategy
                            + ("+" + refinement["operation"] if refinement else ""),
                            generator=route.name if route else "default",
                            family=route.family if route else "",
                            model=router.resolved_models.get(route.name, "mock")
                            if route
                            else cfg.llm.model,
                        )
                        dump(attempt_file, candidate)
                    check_file = task / "attempts" / f"{cid}_{attempt}_check.json"
                    check = (
                        read(check_file)
                        if check_file.exists()
                        else verifier.verify(product, candidate.text)
                    )
                    dump(check_file, check)
                    if check.get("review_unavailable"):
                        dump(passed, check)
                        return None
                    if check["passed"]:
                        dump(saved, candidate)
                        dump(passed, check)
                        event(event="candidate_finished", product=label, candidate=cid, passed=True)
                        return candidate
                    repair = {"text": candidate.text, "issues": check}
                    if attempt == cfg.repair_attempts:
                        dump(passed, check)
                except BudgetExceeded:
                    raise
                except LLMError as exc:
                    cause = exc.__cause__
                    dump(
                        error_file,
                        {"error": type(exc).__name__, "cause": type(cause).__name__},
                    )
                    dump(
                        passed,
                        {
                            "passed": False,
                            "hard_issues": ["模型请求未形成有效稿件"],
                            "request_error": read(error_file),
                        },
                    )
                    return None
            event(event="candidate_finished", product=label, candidate=cid, passed=False)
            return None

        # Interleave families so the first wave reaches multiple upstream models.
        jobs = [
            (route_index * len(cfg.strategies) + strategy_index + 1, route, strategy, None)
            for strategy_index, strategy in enumerate(cfg.strategies)
            for route_index, route in enumerate(cfg.generators)
        ]
        generated = bounded_map(generate_one, jobs, args.workers)
        candidates = sorted((c for c in generated if c is not None), key=lambda c: c.id)
        audit = {candidate.id: hard_issues(candidate.text, product) for candidate in candidates}
        dump(task / "preselection_audit.json", audit)
        candidates = [candidate for candidate in candidates if not audit[candidate.id]]
        if not candidates:
            raise ValueError(f"{label}元版没有合格新稿；保留全部失败记录")
        all_candidates = [*baselines, *candidates]
        for c in baselines:
            dump(task / "candidates" / f"{c.id}.json", c)
        observations = []
        obs_file = task / "observations.jsonl"
        if obs_file.exists():
            observations = [
                json.loads(line)
                for line in obs_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        state = {"phase": "coarse"}
        observation_lock = threading.RLock()

        def sink(
            row,
            state=state,
            obs_file=obs_file,
            observations=observations,
            observation_lock=observation_lock,
        ):
            row["phase"] = state["phase"]
            row["pool_signature"] = state["pool_signature"]
            row["preview_score"] = (
                row["exposure"]["score"] / row["exposure"]["n"] if row["exposure"]["n"] else 0
            )
            with observation_lock:
                with obs_file.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                observations.append(row)

        evaluators = {
            name: RecommendationEvaluator(judge, product, pool, cfg, sink)
            for name, judge in judges.items()
        }

        def evaluate(
            selection,
            query_list,
            shared,
            observations=observations,
            state=state,
            evaluators=evaluators,
            observation_lock=observation_lock,
        ):
            result = {c.id: [] for c in selection}
            state["pool_signature"] = fingerprint([c.model_dump() for c in selection])

            def evaluate_query(job):
                query, judge_name = job
                with observation_lock:
                    indexed = {
                        (r["candidate_id"], r["repeat"]): r
                        for r in observations
                        if r["phase"] == state["phase"]
                        and r["query_id"] == query.id
                        and r["judge"] == judge_name
                        and r.get("pool_signature") == state["pool_signature"]
                        and r["candidate_id"] in result
                    }
                expected = {(cid, repeat) for cid in result for repeat in range(cfg.repetitions)}
                cached = list(indexed.values())
                if set(indexed) != expected:
                    generated = evaluators[judge_name].evaluate_pool(
                        selection, [query], shared=shared, judge=judge_name
                    )
                    cached = [r for values in generated.values() for r in values]
                return cached

            query_jobs = [(query, name) for query in query_list for name in evaluators]
            for cached in bounded_map(evaluate_query, query_jobs, args.workers):
                for row in cached:
                    result[row["candidate_id"]].append(row)
            return {cid: preview_metrics(rows) for cid, rows in result.items()}

        refinement_plans = []
        metric = (
            "mean_formal_formula_score"
            if cfg.research.enabled and cfg.research.selection_metric == "formal_exposure"
            else "mean_preview_score"
        )
        if cfg.research.enabled:
            parent_index = {c.id: c for c in all_candidates}

            def evaluate_round(
                selection, round_index, evaluate=evaluate, state=state, metric=metric, task=task
            ):
                state["phase"] = f"coarse_{round_index}"
                scores = evaluate(selection, coarse_queries, True)
                if metric == "mean_formal_formula_score":
                    for row in scores.values():
                        row["theme_scores"] = row["theme_formal_scores"]
                dump(task / f"research/opt_scores_{round_index}.json", scores)
                return scores

            def refine(
                plans,
                generate_one=generate_one,
                parent_index=parent_index,
                audit=audit,
                task=task,
                product=product,
                refinement_plans=refinement_plans,
                jobs=jobs,
            ):
                refinement_jobs = []
                for plan in plans:
                    refinement_plans.append(plan)
                    parent = parent_index[plan["parent_id"]]
                    route = next((r for r in cfg.generators if r.name == parent.generator), None)
                    refinement_jobs.append(
                        (
                            len(jobs) + len(refinement_plans),
                            route,
                            parent.strategy.split("+")[0],
                            {**plan, "parent_text": parent.text},
                        )
                    )
                additions = bounded_map(generate_one, refinement_jobs, args.workers)
                for candidate in additions:
                    if candidate is not None:
                        audit[candidate.id] = hard_issues(candidate.text, product)
                        parent_index[candidate.id] = candidate
                dump(task / "preselection_audit.json", audit)
                return [c for c in additions if c is not None and not audit[c.id]]

            def combine(
                selection,
                scores,
                metric=metric,
                payload_base=payload_base,
                product=product,
                task=task,
                parent_index=parent_index,
                audit=audit,
            ):
                parents = synthesis_parents(
                    selection, scores, metric, cfg.editorial.synthesis_sources
                )
                candidate = synthesize_candidate(
                    parents=parents,
                    context=payload_base,
                    product=product,
                    config=cfg,
                    router=router,
                    verifier=verifier,
                    output=task,
                )
                if candidate is not None:
                    parent_index[candidate.id] = candidate
                    audit[candidate.id] = hard_issues(candidate.text, product)
                    dump(task / "preselection_audit.json", audit)
                return [candidate]

            searched = search_strategies(
                all_candidates,
                cfg.research,
                metric,
                evaluate_round,
                refine,
                lambda name, value, task=task: dump(task / "research" / name, value),
                combine=combine if cfg.editorial.enabled and cfg.editorial.synthesis else None,
            )
            candidates = [c for c in searched.candidates if c.id not in {b.id for b in baselines}]
            coarse = searched.scores
            by_id = {c.id: c for c in candidates}
            shortlist = [by_id[cid] for cid in searched.archive["shortlist"]]
        else:
            coarse = evaluate(all_candidates, coarse_queries, True)
            shortlist = sorted(
                candidates,
                key=lambda c: (-coarse[c.id][metric], -coarse[c.id]["mrr"], c.id),
            )[:2]
        dump(task / "coarse.json", coarse)
        state["phase"] = "validation"
        val = {}
        for candidate in [*baselines, *shortlist]:
            val.update(evaluate([candidate], splits["val"], False))
        dump(task / "validation.json", val)
        selected = choose_validation(shortlist, val, metric)
        release = choose_validation([*baselines, *shortlist], val, metric)
        decision = {
            "best_new_candidate": selected.id,
            "release_choice": release.id,
            "selection_split": "val",
            "coarse_used_only_for_shortlist": True,
            "selection_metric": metric,
        }
        if (task / "decision.json").exists() and read(task / "decision.json") != decision:
            raise ValueError("恢复过程不得更改已冻结选择")
        dump(task / "decision.json", decision)
        state["phase"] = "test"
        test = {}
        for candidate in [*baselines, selected]:
            test.update(evaluate([candidate], splits["test"], False))
        dump(task / "test.json", test)
        (task / "new_candidate.txt").write_bytes(selected.text.encode("utf-8"))
        report = {
            **decision,
            "product": label,
            "model": selected.model,
            "strategy": selected.strategy,
            "accepted_new_candidates": len(candidates),
            "requested_new_candidates": len(jobs),
            "requested_refinements": len(refinement_plans),
            "judges": list(judges),
            "research": cfg.research.model_dump(),
            "editorial": cfg.editorial.model_dump(),
            "preselection_audit": audit,
            "coarse": coarse,
            "validation": val,
            "test": test,
            "official_score": None,
            "evaluation_kind": "mock" if cfg.llm.provider == "fake" else "local_proxy",
            "effect_validated": False,
            "limitations": [
                "固定背景仅来自网站已公开事实引文片段，不是完整站点候选池。",
                "30条Query此前已公开；测试仅对本轮Editor隔离，不代表官方隐藏测试。",
                "两题独立最大化本题目标文案曝光，无组合评分或互补定位约束。",
                "新模型与Prompt同时升级，不能据此单独归因模型体量。",
            ],
        }
        dump(task / "report.json", report)
        completed[label] = {"path": str(task.resolve()), "report": report}
        dump(output / "results.json", completed)
        event(event="task_complete", product=label, selected=selected.id, model=selected.model)
    dump(output / "usage.json", provider.usage)


if __name__ == "__main__":
    main()
