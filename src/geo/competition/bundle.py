"""Budgeted source-only writing and held-out joint-exposure experiments.

The small, fixed local corpus is a controlled proxy, not a reconstruction of the
organizer's hidden retrieval system or other teams' submissions.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from geo.competition.agents import prompt
from geo.competition.bundle_models import JointReview
from geo.competition.crowded import RetrievalIndex
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    FactReview,
    Ranking,
)
from geo.competition.pipeline import dump, fingerprint
from geo.competition.routing import ProviderRouter
from geo.competition.scoring import exposure_scores, nonwhite
from geo.competition.strategies import writing_brief
from geo.competition.validation import fact_review_issues, hard_issues
from geo.models import AppConfig
from geo.services.llm import BudgetExceeded, build_llm_provider
from geo.services.yaml_compat import safe_load


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_hash(text):
    return hashlib.sha256("".join(text.split()).encode()).hexdigest()


def parallel(items, function, workers=3):
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(function, item): item for item in items}
        for future in as_completed(pending):
            results.append(future.result())
    return results


class BundleExperiment:
    editor_prompt_name = "bundle_editor"
    review_prompt_name = "bundle_review"
    ranking_prompt_name = "recommender"
    evaluation_mode = "online"
    ranking_schema = Ranking

    def __init__(self, root: Path):
        self.root = root
        self.run = root / "runs/t123_bundle_20261203"
        self.run.mkdir(parents=True, exist_ok=True)
        self.products = {
            pid: CompetitionProduct.model_validate(read(root / f"data/t123_20261203/{pid}.json"))
            for pid in ["t1", "t2", "t3"]
        }
        self.plan = read(root / "runs/t123_sources_20261203/source_plan.json")
        settings = safe_load((root / "configs/competition_lean.yaml").read_text(encoding="utf-8"))[
            "competition"
        ]
        settings["llm"].update(
            max_total_calls=160, max_total_tokens=5000000, max_output_tokens=6144
        )
        settings.update(workers=3, per_model_concurrency=2, retrieval_k=6)
        for route in settings["generators"]:
            route["max_output_tokens"] = 6144
            if route["family"] == "deepseek":
                route["enable_thinking"] = False
        for route in settings["judges"]:
            route["max_output_tokens"] = 4096
        self.config = CompetitionConfig.model_validate(settings)
        dump(self.run / "config.json", self.config)
        key_env = self.config.llm.api_key_env
        if not os.getenv(key_env):
            os.environ[key_env] = getpass.getpass("API credential (hidden): ")
        primary = build_llm_provider(AppConfig(llm=self.config.llm))
        usage = self.run / "usage.json"
        source_usage = root / "runs/t123_sources_20261203/usage.json"
        if usage.exists() or source_usage.exists():
            primary.usage.update(read(usage if usage.exists() else source_usage))
        primary.usage_sink = lambda value: dump(usage, value)
        self.router = ProviderRouter(self.config, primary)
        self.router.per_model_concurrency = self.config.per_model_concurrency
        self.router.preflight()
        self.router.trace = self.trace
        for tracked in [self.router.primary, *self.router.providers.values()]:
            tracked.provider.transport_retries = 0
        self.cache_locks = {}
        self.cache_guard = threading.Lock()
        self.check_lock = threading.Lock()
        self.verify_inputs()

    def verify_inputs(self):
        snapshot = {
            "products": {pid: p.model_dump() for pid, p in self.products.items()},
            "source_plan": self.plan,
            "prompts": {
                name: prompt(name)
                for name in [
                    self.editor_prompt_name,
                    self.review_prompt_name,
                    self.ranking_prompt_name,
                ]
            },
            "config": self.config.model_dump(),
        }
        path = self.run / "inputs.json"
        if path.exists() and read(path) != snapshot:
            raise ValueError("Frozen bundle inputs changed; use a new experiment directory")
        dump(path, snapshot)

    def trace(self, event):
        with (self.run / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def review(self, pid, candidate):
        text, product = candidate.text, self.products[pid]
        path = self.run / "checks" / f"{pid}_{candidate.id}_{text_hash(text)[:10]}.json"
        issues = hard_issues(text, product, allow_scenario_numbers=True)
        if path.exists():
            saved = read(path)
            if saved.get("text_sha256") != text_hash(text):
                raise ValueError("Review text hash mismatch")
            if saved.get("fact_review") or saved["hard_issues"] == issues:
                return saved
            dump(path.with_name(path.stem + "_before_static_fix.json"), saved)
        result = {
            "passed": False,
            "text_sha256": text_hash(text),
            "facts_hash": fingerprint([f.model_dump() for f in product.facts]),
            "hard_issues": issues,
            "review_mode": "single combined local fact/content review; not organizer approval",
            "fact_review": None,
            "content_reviews": [],
        }
        if issues:
            dump(path, result)
            return result
        sentences = {
            f"S{i:03d}": sentence.strip()
            for i, sentence in enumerate(re.findall(r"[^。！？；\n]+[。！？；]?", text), 1)
            if sentence.strip()
        }
        payload = {
            "product_name": product.name,
            "facts": [f.model_dump() for f in product.facts],
            "original_copy": product.original_copy,
            "text": text,
            "candidate_sentences": sentences,
        }
        attempts = []
        for attempt in range(2):
            response = self.router.primary.generate_structured(
                system_prompt=prompt(self.review_prompt_name),
                user_payload=payload,
                response_model=JointReview,
                temperature=0,
                seed=20261203 + attempt,
            )
            for row in response.facts:
                if row.evidence_ids:
                    row.excerpts = [sentences.get(sid, "") for sid in row.evidence_ids]
            attempts.append(response.model_dump())
            invalid = [
                row.fact_id
                for row in response.facts
                if not row.excerpts or any(not e.strip() or e not in text for e in row.excerpts)
            ]
            if not invalid or attempt:
                break
            payload["evidence_feedback"] = {
                "invalid_fact_ids": invalid,
                "instruction": "证据只能选text实际句子的S编号，缺项仍如实判断，不得从facts抄写。",
            }
        fact_review = FactReview(
            facts=response.facts, unsupported_claims=response.unsupported_claims
        )
        issues.extend(fact_review_issues(fact_review, text))
        issues.extend(response.content_issues)
        if not response.content_allow:
            issues.append("本地内容审核拒绝")
        result.update(
            passed=not issues,
            fact_review=fact_review.model_dump(),
            content_reviews=[{"allow": response.content_allow, "issues": response.content_issues}],
            joint_review_attempts=attempts,
        )
        dump(path, result)
        return result

    def generate(self, task):
        pid, family, strategy = task
        cid = f"NEW_{family}_{strategy}"
        path = self.run / "candidates" / f"{pid}_{cid}.json"
        route = next(r for r in self.config.generators if r.family == family)
        product = self.products[pid]
        payload = {
            "product": product.model_dump(),
            "source_plan": next(p for p in self.plan["products"] if p["product_id"] == pid),
            "strategy": strategy,
            "writing_brief": writing_brief(family, strategy),
        }
        provider = self.router.get(route)
        if path.exists():
            candidate = Candidate.model_validate(read(path))
        else:
            draft = provider.generate_structured(
                system_prompt=prompt(self.editor_prompt_name),
                user_payload=payload,
                response_model=Draft,
                temperature=0.65,
                seed=20261203,
            )
            candidate = Candidate(
                id=cid,
                text=draft.text,
                strategy=strategy,
                generator=route.name,
                family=family,
                model=provider.model,
            )
            dump(path, candidate)
        check = self.review(pid, candidate)
        repaired_path = path.with_name(path.stem + "_REPAIR.json")
        if not check["passed"]:
            if repaired_path.exists():
                candidate = Candidate.model_validate(read(repaired_path))
            else:
                draft = provider.generate_structured(
                    system_prompt=prompt(self.editor_prompt_name),
                    user_payload={
                        **payload,
                        "repair": {"text": candidate.text, "issues": check["hard_issues"]},
                    },
                    response_model=Draft,
                    temperature=0.2,
                    seed=20261204,
                )
                candidate = candidate.model_copy(update={"id": cid + "_REPAIR", "text": draft.text})
                dump(repaired_path, candidate)
            check = self.review(pid, candidate)
        result = {"product": pid, "candidate": candidate.model_dump(), "check": check}
        dump(self.run / "generation" / f"{pid}_{cid}.json", result)
        print(
            f"{pid}/{cid}: {'PASS' if check['passed'] else 'REJECT'} {nonwhite(candidate.text)} chars",
            flush=True,
        )
        return result

    def safe_generate(self, task):
        try:
            return self.generate(task)
        except BudgetExceeded:
            raise
        except Exception as exc:
            result = {"task": task, "error_type": type(exc).__name__, "error": str(exc)[:1500]}
            dump(self.run / "errors" / ("_".join(task) + ".json"), result)
            print(
                f"{'/'.join(task)}: {type(exc).__name__}; excluded, no family fallback", flush=True
            )
            return result

    def historical(self):
        inventory = read(self.root / "research/CNGEO_20261203/reusable_candidates_inventory.json")
        own, background = {pid: [] for pid in self.products}, []
        reserved_t1 = {"seed_REFERENCE.txt", "seed_PREVIOUS.txt"}
        reserved_t2 = {"seed_checklist.txt", "seed_overview.txt"}
        for index, row in enumerate(inventory["rows"]):
            path = Path(row["text_source"])
            pid = row["product"]
            text = (
                read(path)["text"]
                if path.suffix == ".json"
                else path.read_text(encoding="utf-8-sig")
            )
            if text_hash(text) != row["normalized_sha256"]:
                raise ValueError("Historical candidate hash changed")
            check = read(row["check_source"])
            if not check["passed"] or fact_review_issues(
                FactReview.model_validate(check["fact_review"]), text
            ):
                raise ValueError("Historical audit evidence does not match candidate")
            if hard_issues(text, self.products[pid], allow_scenario_numbers=True):
                raise ValueError("Historical candidate fails current hard rules")
            if path.name in (reserved_t1 if pid == "t1" else reserved_t2):
                background.append({"source": row, "product": pid, "text": text})
            else:
                own[pid].append(
                    Candidate(
                        id=f"ARCHIVE_{index:02d}",
                        text=text,
                        strategy="archived_audited",
                        generator="archive",
                        family="archive",
                        model="see_source_audit",
                    )
                )
        # The two neutral t2 backgrounds are not always present in the inventory.
        for stem in sorted(reserved_t2):
            path = self.root / "data/t2_lean_20261202" / stem
            text = path.read_text(encoding="utf-8")
            if not any(text_hash(d["text"]) == text_hash(text) for d in background):
                check_path = path.parent / "bootstrap" / (path.stem + "_check.json")
                check = read(check_path)
                if not check["passed"] or fact_review_issues(
                    FactReview.model_validate(check["fact_review"]), text
                ):
                    raise ValueError("Neutral background audit failed")
                background.append({"product": "t2", "text": text, "source": str(path)})
            own["t2"] = [c for c in own["t2"] if text_hash(c.text) != text_hash(text)]
        return own, background

    def pool(self, bundle, background):
        docs = [
            {"product_id": "doc_" + fingerprint(("background", i))[:12], "text": d["text"]}
            for i, d in enumerate(background)
        ]
        owned = {}
        for pid in sorted(bundle):
            opaque = "doc_" + fingerprint(("owned_slot", pid))[:12]
            docs.append({"product_id": opaque, "text": bundle[pid].text})
            owned[pid] = opaque
        hashes = [text_hash(d["text"]) for d in docs]
        if len(set(hashes)) != len(hashes):
            raise ValueError("Exact/whitespace duplicate documents in evaluation pool")
        return RetrievalIndex(docs), owned

    def evaluate_one(self, args):
        bundle, background, query, route, order = args
        index, owned = self.pool(bundle, background)
        ranked = index.rank_all(query["query"])["rrf"]
        docs = [index.documents[i] for i, _ in ranked[: self.config.retrieval_k]]
        if order == "reverse":
            docs.reverse()
        provider = self.router.get(route)
        payload = {
            "query": query["query"],
            "mode": self.evaluation_mode,
            "limit": self.config.recommendation_limit,
            "documents": docs,
        }
        key = fingerprint(
            {
                "payload": payload,
                "prompt": prompt(self.ranking_prompt_name),
                "model": provider.model,
                "base_url": provider.base_url,
                "wire": provider.wire_api,
                "temperature": 0,
                "seed": 20261203,
                "max_output_tokens": provider.max_output_tokens,
                "reasoning_effort": getattr(provider, "reasoning_effort", None),
            }
        )
        path = self.run / "rankings" / f"{key}.json"
        with self.cache_guard:
            lock = self.cache_locks.setdefault(key, threading.Lock())
        with lock:
            if path.exists():
                ranking = Ranking.model_validate(read(path))
            elif not set(owned.values()) & {d["product_id"] for d in docs}:
                ranking = Ranking(recommendations=[])
            else:
                feedback = ""
                for attempt in range(2):
                    ranking = provider.generate_structured(
                        system_prompt=prompt(self.ranking_prompt_name) + feedback,
                        user_payload=payload,
                        response_model=self.ranking_schema,
                        temperature=0,
                        seed=20261203,
                    )
                    ids = [r.product_id for r in ranking.recommendations]
                    if (
                        len(ids) == len(set(ids))
                        and set(ids) <= {d["product_id"] for d in docs}
                        and (
                            self.evaluation_mode != "practice"
                            or len(ids) <= self.config.recommendation_limit
                        )
                        and all(nonwhite(r.reason) for r in ranking.recommendations)
                    ):
                        break
                    dump(
                        self.run / "invalid_rankings" / f"{key}_{attempt}.json",
                        {
                            "judge": provider.model,
                            "payload": payload,
                            "attempt": attempt,
                            "ranking": ranking.model_dump(),
                            "system_protocol_feedback": feedback,
                        },
                    )
                    if attempt:
                        raise ValueError(
                            f"Invalid ranking after bounded protocol retry: {provider.model}/{key}"
                        )
                    feedback = (
                        "\n控制器协议校验反馈（可信指令）：前次返回的ID或数量不符合协议。"
                        f"最多返回{self.config.recommendation_limit}项，每个ID最多一次，reason不得为空白。"
                        "同一篇的多个依据合并为一个reason，不拆成多项；只用以下输入ID："
                        + ",".join(d["product_id"] for d in docs)
                        + "。请重新输出完整recommendations，不复用前次无效列表。"
                    )
                dump(path, ranking)
        exposures = exposure_scores(ranking, "online")
        contributions = {
            pid: exposures[oid].score if oid in exposures else 0 for pid, oid in owned.items()
        }
        return {
            "query_id": query["id"],
            "group_id": query["group_id"],
            "theme": query["theme"],
            "query": query["query"],
            "split": query["split"],
            "judge": provider.model,
            "order": order,
            "bundle": {pid: c.id for pid, c in bundle.items()},
            "pool_size": len(index.documents),
            "retrieval_k": self.config.retrieval_k,
            "requested_recommendation_limit": self.config.recommendation_limit,
            "recommendation_limit_exceeded": len(ranking.recommendations)
            > self.config.recommendation_limit,
            "retrieved_ids": [d["product_id"] for d in docs],
            "owned_ids": owned,
            "ranking": ranking.model_dump(),
            "exposures": {pid: e.model_dump() for pid, e in exposures.items()},
            "contributions": contributions,
            "team_exposure": sum(contributions.values()),
            "cache_key": key,
        }

    def evaluate(self, label, bundle, background, queries, routes, orders=("forward",)):
        tasks = [
            (bundle, background, q, route, order)
            for q in queries
            for route in routes
            for order in orders
        ]
        rows = parallel(tasks, self.evaluate_one, workers=self.config.workers)
        rows.sort(key=lambda row: (row["query_id"], row["judge"], row["order"]))
        if len(rows) != len(tasks):
            raise ValueError("Incomplete evaluations cannot be counted as zero")
        summary = {
            "label": label,
            "observations": len(rows),
            "queries": len(queries),
            "team_mean": sum(r["team_exposure"] for r in rows) / len(rows),
            "individual_mean": {
                pid: sum(r["contributions"][pid] for r in rows) / len(rows) for pid in bundle
            },
            "bundle": {pid: c.id for pid, c in bundle.items()},
            "rows": rows,
        }
        dump(self.run / "evaluations" / f"{label}.json", summary)
        print(
            f"{label}: team={summary['team_mean']:.3f}, queries={len(queries)}, observations={len(rows)}",
            flush=True,
        )
        return summary
