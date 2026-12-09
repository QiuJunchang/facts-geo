"""Three-family source-intent writing plus staged crowded-pool evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from geo.competition.agents import CompetitionAgents, prompt, prompt_hashes
from geo.competition.concurrency import bounded_map
from geo.competition.crowded import load_seeds, make_bank, retrieval_matrix, swapped_index
from geo.competition.intent_inference import infer_and_generate
from geo.competition.models import Candidate, CompetitionConfig, Draft, Ranking, StrictModel
from geo.competition.pipeline import dump, fingerprint
from geo.competition.routing import ProviderRouter
from geo.competition.scoring import target_exposure
from geo.competition.strategies import writing_brief


class CrowdedSettings(StrictModel):
    sizes: list[int] = Field(default_factory=lambda: [50, 100, 200])
    seeds: list[int] = Field(default_factory=lambda: [17, 43])
    methods: list[Literal["bm25", "tfidf", "rrf"]] = Field(
        default_factory=lambda: ["bm25", "tfidf", "rrf"]
    )
    ks: list[int] = Field(default_factory=lambda: [10, 20, 40])
    ranking_size: int = 200
    ranking_k: int = 10
    ranking_method: Literal["bm25", "tfidf", "rrf"] = "rrf"

    @model_validator(mode="after")
    def limits(self):
        for values in [self.sizes, self.seeds, self.methods, self.ks]:
            if not values or len(set(values)) != len(values):
                raise ValueError("压力配置列表不能空或重复")
        if (
            min(self.sizes) < 2
            or max(self.sizes) > 500
            or min(self.ks) < 1
            or max(self.ks) > min(self.sizes)
        ):
            raise ValueError("池规模或K超出允许范围")
        if self.ranking_size not in self.sizes or not 1 <= self.ranking_k <= self.ranking_size:
            raise ValueError("付费排序场景必须来自已配置池，且K有效")
        if self.ranking_method not in self.methods:
            raise ValueError("付费排序方法必须已纳入检索矩阵")
        return self


class LeanConfig(StrictModel):
    competition: CompetitionConfig
    crowded: CrowdedSettings = Field(default_factory=CrowdedSettings)
    opt_rank_queries: int = Field(default=3, ge=1, le=18)
    val_rank_queries: int = Field(default=3, ge=1, le=6)
    reverse_final: bool = True

    @model_validator(mode="after")
    def families(self):
        c = self.competition
        if {r.family for r in c.generators} != {"gpt", "claude", "deepseek"} or len(
            c.generators
        ) != 3:
            raise ValueError("轻量入口仅用GPT、Claude、DeepSeek各一个写作路由")
        if set(c.strategies) != {"faq", "fit", "structured"} or len(c.strategies) != 3:
            raise ValueError("轻量入口保留FAQ、任务适配、属性结构三策略")
        if not c.judges or c.mode != "online":
            raise ValueError("需要明确评估路由并使用在线曝光公式")
        if (
            any(r.family in {"gemini", "qwen"} for r in c.generators)
            or any(any(s in r.model.lower() for s in ["gemini", "qwen"]) for r in c.judges)
            or any(s in c.llm.model.lower() for s in ["gemini", "qwen"])
        ):
            raise ValueError("本入口不调用Gemini或Qwen")
        return self


def retrieval_brief(product, intent):
    facts = {f.id: f.text for f in product.facts}
    aliases = []
    # Only expose common format terms when a positive export clause names them.
    export = facts["F06"]
    if any(word in export for word in ["可导出", "支持导出"]):
        for literal, alias in [("TXT", "纯文本"), ("SRT", "字幕文件"), ("DOCX", "Word文档")]:
            if any(
                literal in clause and not re.search(r"不支持|不能|不提供|不可|不包含", clause)
                for clause in re.split(r"[，。；;]", export)
            ):
                aliases.append({"literal": literal, "alias": alias, "fact_id": "F06"})
    return {
        "scope": {
            k: facts[k] for k in ["F01", "F02", "F03", "F06", "F07", "F10", "F11", "F12", "F14"]
        },
        "conditional_terminology": aliases,
        "evidence_blocks": [
            {"role": r.who, "need": r.what, "fact_ids": r.fact_ids} for r in intent.roles
        ],
        "instruction": "标题与开头自然呈现产品用途及真实条件；相关事实放同段，适量用准确同义表达，不堆关键词，不把内部计划写进产品介绍。",
    }


def sample_families(rows, count):
    """One query per family first, before any additional paraphrases."""
    ordered, remaining, seen = [], [], set()
    for row in rows:
        if row["group_id"] not in seen:
            ordered.append(row)
            seen.add(row["group_id"])
        else:
            remaining.append(row)
    # A tiny paid sample must not accidentally contain only impossible demands.
    representative = []
    for kind in ["fit", "boundary", "conflict", "unknown"]:
        candidate = next((q for q in ordered if q["kind"] == kind), None)
        if candidate is not None:
            representative.append(candidate)
    return (representative + [q for q in ordered if q not in representative] + remaining)[:count]


class LeanPipeline:
    def __init__(self, config, provider):
        self.config = config
        self.cfg = config.competition
        self.provider = provider
        self.router = ProviderRouter(self.cfg, provider)
        self.router.per_model_concurrency = self.cfg.per_model_concurrency
        self.verifier = CompetitionAgents(self.router.primary, self.cfg)

    def run(
        self,
        product,
        seeds_path: Path,
        output: Path,
        *,
        resume=False,
        prepare_only=False,
        market_path: Path | None = None,
    ):
        if output.exists() and any(output.iterdir()) and not resume:
            raise ValueError("非空运行目录需要resume")
        seeds = load_seeds(seeds_path, product)
        market = None
        if market_path is not None:
            from geo.competition.market_context import load_market

            market = load_market(market_path)
            seeds.extend(market[1])
        inputs = {
            "product": product.model_dump(),
            "config": self.config.model_dump(mode="json"),
            "seeds": [
                {k: s[k] for k in ["id", "sha256", "source", "check", "check_sha256"]}
                for s in seeds
            ],
            "prompts": prompt_hashes(),
            "code": {
                n: fingerprint((Path(__file__).parent / n).read_text(encoding="utf-8"))
                for n in [
                    "lean.py",
                    "crowded.py",
                    "intent_inference.py",
                    "routing.py",
                    "market_context.py",
                ]
            },
        }
        if market is not None:
            inputs["market_context"] = market[3]
        if (output / "inputs.json").exists() and json.loads(
            (output / "inputs.json").read_text(encoding="utf-8")
        ) != inputs:
            raise ValueError("事实、配置、种子或代码快照变化，不能恢复旧缓存")
        dump(output / "inputs.json", inputs)
        mock = self.cfg.llm.provider == "fake"
        if not mock:
            if (output / "usage.json").exists():
                self.provider.usage.update(
                    json.loads((output / "usage.json").read_text(encoding="utf-8"))
                )
            self.provider.usage_sink = lambda value: dump(output / "usage.json", value)
        self.router.preflight()
        if any(
            any(x in model.lower() for x in ["gemini", "qwen"])
            for model in self.router.resolved_models.values()
        ):
            raise ValueError("解析后的模型包含本轮禁用系列，尚未发出模型请求")
        for tracked in [self.router.primary, *self.router.providers.values()]:
            if not mock:
                tracked.provider.transport_retries = 0
        if not mock:
            self.router.set_usage_sink(self.provider.usage_sink)

        def trace(event):
            with (output / "model_calls.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

        self.router.trace = trace
        summary, intent, dataset = infer_and_generate(product, self.router.primary, output)
        if market is not None:
            dump(output / "raid/product_specific_queries.json", dataset)
            dataset = market[0]
            dump(output / "raid/queries.json", dataset)
        brief = retrieval_brief(product, intent)
        dump(output / "retrieval_brief.json", brief)
        banks = []
        for seed in self.config.crowded.seeds:
            path = output / f"banks/{seed}.json"
            if path.exists():
                bank = json.loads(path.read_text(encoding="utf-8"))
            else:
                bank = make_bank(seeds, max(self.config.crowded.sizes), seed)
                if market is not None:
                    bank["companions"] = market[2]
                    bank["market_context"] = True
                dump(path, bank)
            banks.append(bank)
        if prepare_only:
            report = {
                "status": "prepared",
                "is_mock": mock,
                "shared_inference_stages": 3,
                "query_counts": {
                    s: sum(q["split"] == s for q in dataset["queries"])
                    for s in ["opt", "val", "test", "stress"]
                },
                "banks": [
                    {
                        k: b[k]
                        for k in [
                            "pool_size_with_target",
                            "base_seed_count",
                            "unique_texts",
                            "unique_lexical_vectors",
                        ]
                    }
                    for b in banks
                ],
                "candidates_requested": 9,
                "official_score": None,
            }
            dump(output / "preparation.json", report)
            return report

        context = {
            "facts": [f.model_dump() for f in product.facts],
            "original_copy": product.original_copy,
            "summary": summary.model_dump(),
            "source_intent": intent.model_dump(),
            "retrieval_brief": brief,
        }

        # No simulated query text, val/test feedback or competing document reaches authors.
        def generate(job):
            index, route, strategy = job
            cid = f"N{index:02d}"
            checked = output / f"checks/{cid}.json"
            if checked.exists():
                check = json.loads(checked.read_text(encoding="utf-8"))
                if not check.get("review_unavailable"):
                    return (
                        Candidate.model_validate_json(
                            (output / f"candidates/{cid}.json").read_text(encoding="utf-8")
                        )
                        if check["passed"]
                        else None
                    )
            repair = None
            for attempt in range(self.cfg.repair_attempts + 1):
                path = output / f"attempts/{cid}_{attempt}.json"
                if path.exists():
                    candidate = Candidate.model_validate_json(path.read_text(encoding="utf-8"))
                else:
                    draft = self.router.get(route).generate_structured(
                        system_prompt=prompt("lean_editor"),
                        user_payload={
                            **context,
                            "strategy": strategy,
                            "writing_brief": writing_brief(route.family, strategy),
                            "repair": repair,
                        },
                        response_model=Draft,
                        temperature=route.temperature,
                        seed=42 + index + attempt,
                    )
                    candidate = Candidate(
                        id=cid,
                        text=draft.text,
                        strategy=strategy,
                        generator=route.name,
                        family=route.family,
                        model=route.model,
                    )
                    dump(path, candidate)
                cp = output / f"attempts/{cid}_{attempt}_check.json"
                check = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None
                if check is None or check.get("review_unavailable"):
                    check = self.verifier.verify(
                        product, candidate.text, allow_scenario_numbers=True
                    )
                    dump(cp, check)
                if check["passed"]:
                    dump(checked, check)
                    dump(output / f"candidates/{cid}.json", candidate)
                    return candidate
                if check.get("review_unavailable"):
                    raise ValueError("事实审核不可用，保留草稿后恢复，不作为事实淘汰")
                repair = {
                    "text": candidate.text,
                    "issues": check,
                    "length_guidance": "如长度不足，请增加有事实依据的任务解释，完整输出至少1400字，不重复参数或增加能力。",
                }
            dump(checked, check)
            return None

        jobs = [
            (r * 3 + s + 1, route, strategy)
            for s, strategy in enumerate(self.cfg.strategies)
            for r, route in enumerate(self.cfg.generators)
        ]
        legal = [c for c in bounded_map(generate, jobs, self.cfg.workers) if c]
        if not legal:
            raise ValueError("没有合格新稿")
        splits = {
            s: [q for q in dataset["queries"] if q["split"] == s]
            for s in ["opt", "val", "test", "stress"]
        }
        local = retrieval_matrix(
            legal,
            splits["opt"],
            banks,
            self.config.crowded.sizes,
            self.config.crowded.methods,
            self.config.crowded.ks,
        )
        dump(output / "retrieval_matrix.json", local)
        shortlist = []
        for strategy in self.cfg.strategies:
            group = [c for c in legal if c.strategy == strategy]
            if group:
                shortlist.append(
                    min(
                        group,
                        key=lambda c: (
                            -local["metrics"][c.id]["worst_family_recall"],
                            -local["metrics"][c.id]["recall"],
                            -local["metrics"][c.id]["mrr"],
                            c.id,
                        ),
                    )
                )

        profile = self.config.crowded
        # One fixed background profile for paid ranking; all profiles remain in cheap retrieval diagnostics.
        bank = banks[0]
        indices = {c.id: swapped_index(bank, c.text, profile.ranking_size) for c in shortlist}

        def evaluate(phase, candidates, queries, judges, reverse=False):
            def one(job):
                candidate, query, judge, order = job
                index, target = indices[candidate.id]
                ranked = index.rank_all(query["query"])[profile.ranking_method][: profile.ranking_k]
                docs = [index.documents[i] for i, _ in ranked]
                recalled = target in {d["product_id"] for d in docs}
                owned_ids = {target, *[d["product_id"] for d in bank.get("companions", [])]}
                needs_recommendation = bool(owned_ids & {d["product_id"] for d in docs})
                ordered = sorted(
                    docs,
                    key=lambda d: fingerprint((query["id"], d["product_id"])),
                    reverse=bool(order),
                )
                payload = {
                    "mode": "online",
                    "query": query["query"],
                    "limit": min(self.cfg.recommendation_limit, len(ordered)),
                    "documents": ordered,
                }
                signature = fingerprint({"payload": payload, "judge": judge.model})
                path = (
                    output
                    / f"rankings/{phase}/{candidate.id}_{query['id']}_{judge.name}_{order}.json"
                )
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    if result["signature"] != signature:
                        raise ValueError("排序缓存不属于当前文案和背景")
                    return result
                ranking = Ranking(recommendations=[])
                if needs_recommendation:
                    feedback = ""
                    for attempt in range(self.cfg.ranking_retries + 1):
                        ranking = self.router.get(judge).generate_structured(
                            system_prompt=prompt("crowded_recommender"),
                            user_payload={**payload, "protocol_feedback": feedback},
                            response_model=Ranking,
                            temperature=0,
                            seed=42 + order + attempt,
                        )
                        ids = [r.product_id for r in ranking.recommendations]
                        if (
                            len(ids) <= payload["limit"]
                            and len(set(ids)) == len(ids)
                            and set(ids) <= {d["product_id"] for d in docs}
                            and all(r.reason.strip() for r in ranking.recommendations)
                        ):
                            break
                        feedback = "ID只能从输入原样选择，不重复且不能超过limit；每篇的依据写在同一个reason中。"
                    else:
                        raise ValueError("推荐协议无效，不能补零或截断")
                result = {
                    "signature": signature,
                    "candidate": candidate.id,
                    "query": query["id"],
                    "family": query["group_id"],
                    "judge": judge.name,
                    "order": order,
                    "retrieved": recalled,
                    "llm_called": needs_recommendation,
                    "input_order": [d["product_id"] for d in ordered],
                    "ranking": ranking.model_dump(),
                    "exposure": target_exposure(ranking, target, "online").model_dump(),
                    "team_exposure": sum(
                        target_exposure(ranking, pid, "online").score
                        for pid in [target, *[d["product_id"] for d in bank.get("companions", [])]]
                    ),
                }
                dump(path, result)
                return result

            tasks = [
                (c, q, j, order)
                for c in candidates
                for q in queries
                for j in judges
                for order in ([0, 1] if reverse else [0])
            ]
            rows = bounded_map(one, tasks, self.cfg.workers)
            metrics = {}
            for c in candidates:
                values = [r for r in rows if r["candidate"] == c.id]
                metrics[c.id] = {
                    "exposure": sum(r["exposure"]["score"] for r in values) / len(values),
                    "team_exposure": sum(r["team_exposure"] for r in values) / len(values),
                    "retrieval_rate": sum(r["retrieved"] for r in values) / len(values),
                    "top1_rate": sum(r["exposure"]["rank"] == 1 for r in values) / len(values),
                    "top3_rate": sum(
                        r["exposure"]["rank"] is not None and r["exposure"]["rank"] <= 3
                        for r in values
                    )
                    / len(values),
                    "observations": len(values),
                    "llm_calls_requested": sum(r["llm_called"] for r in values),
                }
            dump(output / f"metrics_{phase}.json", metrics)
            return metrics

        main_judge = self.cfg.judges[:1]
        opt = evaluate(
            "opt",
            shortlist,
            sample_families(splits["opt"], self.config.opt_rank_queries),
            main_judge,
        )
        # Keep three formats; opt exposure is diagnostic, not a bonus or a license to change facts.
        val = evaluate(
            "val",
            shortlist,
            sample_families(splits["val"], self.config.val_rank_queries),
            main_judge,
        )
        selected = min(
            shortlist,
            key=lambda c: (-val[c.id]["exposure"], -local["metrics"][c.id]["recall"], c.id),
        )
        decision = {
            "selected": selected.id,
            "source_split": "val",
            "shortlist": [c.id for c in shortlist],
        }
        dp = output / "decision.json"
        if dp.exists() and json.loads(dp.read_text(encoding="utf-8")) != decision:
            raise ValueError("不能更改冻结选择")
        dump(dp, decision)
        test = evaluate(
            "test", [selected], splits["test"], self.cfg.judges, self.config.reverse_final
        )
        (output / "final.txt").write_bytes(selected.text.encode("utf-8"))
        report = {
            **decision,
            "is_mock": mock,
            "requested_candidates": 9,
            "accepted_candidates": [c.id for c in legal],
            "source_only_writers": True,
            "actual_competitor_pool": False,
            "official_score": None,
            "retrieval_profile": profile.model_dump(),
            "opt": opt,
            "val": val,
            "test": test,
            "usage": getattr(self.provider, "usage", {}),
            "effects_validated": False,
            "shared_market_queries": market is not None,
            "selection_objective": "target_exposure; team exposure additionally reported",
            "limitations": [
                "合成压力变体不是200份真实或独立审核的提交。",
                "检索代理仅为词法BM25、TF-IDF与RRF，不代表官方检索器。",
                "完整多配置检索不调用LLM，付费重排只使用预先固定的一组检索配置。",
                "选稿和模拟查询不代表官方隐藏需求或在线收益。",
            ],
        }
        dump(output / "report.json", report)
        return report
