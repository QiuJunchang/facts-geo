"""P01/P02 practice trials using the shared budgeted bundle writing machinery."""

from __future__ import annotations

import getpass
import json
import os
import threading
from copy import deepcopy
from pathlib import Path

from pydantic import Field

from geo.competition.agents import prompt
from geo.competition.bundle import BundleExperiment, parallel, read, text_hash
from geo.competition.bundle_models import BundleWritingPlan
from geo.competition.models import (
    THEMES,
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    FactReview,
    Ranking,
    Recommendation,
)
from geo.competition.pipeline import dump
from geo.competition.routing import ProviderRouter
from geo.competition.validation import fact_review_issues, hard_issues
from geo.models import AppConfig
from geo.services.llm import build_llm_provider
from geo.services.yaml_compat import safe_load


class PracticeRanking(Ranking):
    recommendations: list[Recommendation] = Field(max_length=5)


def practice_summary(label, rows):
    if not rows:
        raise ValueError("Missing observations cannot be fabricated as zero scores")
    owned = set(rows[0]["owned_ids"])
    if any(set(row["owned_ids"]) != owned for row in rows):
        raise ValueError("Observation sets have inconsistent candidate slots")
    metrics = {}
    for slot in sorted(owned):
        exposures = [row["exposures"].get(row["owned_ids"][slot]) for row in rows]
        metrics[slot] = {
            "preview_mean": sum(e["score"] / e["n"] for e in exposures if e) / len(rows),
            "formal_formula_mean": sum(e["score"] for e in exposures if e) / len(rows),
            "appearance_rate": sum(e is not None for e in exposures) / len(rows),
            "mean_rank_if_listed": sum(e["rank"] for e in exposures if e)
            / sum(e is not None for e in exposures)
            if any(exposures)
            else None,
            "mean_reason_chars_if_listed": sum(e["reason_chars"] for e in exposures if e)
            / sum(e is not None for e in exposures)
            if any(exposures)
            else 0,
        }
    return {
        "label": label,
        "observations": len(rows),
        "queries": len({row["query_id"] for row in rows}),
        "individual": metrics,
        "team_preview_mean": sum(row["preview_mean"] for row in metrics.values()),
        "team_formal_formula_mean": sum(row["formal_formula_mean"] for row in metrics.values()),
        "rows": rows,
    }


def naming_only_false_rejection(check):
    facts = (check.get("fact_review") or {}).get("facts", [])
    if check.get("passed") or len(facts) != 16 or any(f["verdict"] != "supported" for f in facts):
        return False
    claims = check["fact_review"].get("unsupported_claims", [])
    issues = check.get("hard_issues", [])
    name_words = ("名称", "命名", "品牌")
    return (
        bool(claims)
        and all(any(w in claim for w in name_words) for claim in claims)
        and all(
            issue == "本地内容审核拒绝" or any(w in issue for w in name_words) for issue in issues
        )
    )


def public_queries(root):
    source = read(root / "data/scenario_query_references_20261201.json")
    rows = []
    for theme_index, group in enumerate(source["groups"], 1):
        if group["category"] not in THEMES or len(group["queries"]) != 5:
            raise ValueError("Need the original six groups of five public practice queries")
        for index, query in enumerate(group["queries"]):
            split = "val" if index == 1 else "test" if index == 3 else "dev"
            rows.append(
                {
                    "id": f"PRACTICE_{theme_index}_{index + 1}",
                    "group_id": f"PRACTICE_{theme_index}_{index + 1}",
                    "theme": group["category"],
                    "query": query,
                    "split": split,
                }
            )
    if len(rows) != 30 or len({r["query"] for r in rows}) != 30:
        raise ValueError("Practice questions are incomplete or repeated")
    return {
        "source": source["source"],
        "previously_exposed": True,
        "warning": "Public queries previously seen in this project; stage separation is not an unseen hidden-test guarantee",
        "queries": rows,
    }


class PracticePairExperiment(BundleExperiment):
    editor_prompt_name = "practice_editor"
    review_prompt_name = "practice_review"
    ranking_prompt_name = "practice_recommender"
    evaluation_mode = "practice"
    ranking_schema = PracticeRanking

    def __init__(self, root: Path):
        self.root = root
        self.run = root / "runs/practice_pair_20261203"
        self.run.mkdir(parents=True, exist_ok=True)
        self.products = {}
        for pid, folder, name in [
            ("P01", "audio_package_20261201", "听序会议转写"),
            ("P02", "audio_package_146_20261201", "听页会议转写"),
        ]:
            raw = read(root / "data" / folder / "target.json")
            product = CompetitionProduct(
                product_id=pid,
                name=name,
                original_copy=raw["original_copy"],
                facts=[{"id": f["id"], "text": f["text"]} for f in raw["facts"]],
                source=f"User's practice facts: {folder}/target.json; P01=129/600, P02=146/720 confirmed against pasted website evidence",
            )
            self.products[pid] = product
            dump(root / "data/practice_pair_20261203" / f"{pid}.json", product)
        self.dataset = public_queries(root)
        dump(self.run / "queries.json", self.dataset)
        settings = safe_load((root / "configs/competition_lean.yaml").read_text(encoding="utf-8"))[
            "competition"
        ]
        settings["llm"].update(max_total_calls=84, max_total_tokens=3000000, max_output_tokens=6144)
        settings.update(mode="practice", workers=3, per_model_concurrency=2, retrieval_k=16)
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
        if usage.exists():
            primary.usage.update(read(usage))
        primary.usage_sink = lambda value: dump(usage, value)
        self.router = ProviderRouter(self.config, primary)
        self.router.per_model_concurrency = 2
        self.router.preflight()
        self.router.trace = self.trace
        for tracked in [self.router.primary, *self.router.providers.values()]:
            tracked.provider.transport_retries = 0
        self.cache_locks, self.cache_guard = {}, threading.Lock()
        self.plan = (
            read(self.run / "source_plan.json")
            if (self.run / "source_plan.json").exists()
            else None
        )

    def prepare(self):
        if self.plan is None:
            result = self.router.primary.generate_structured(
                system_prompt=prompt("practice_plan"),
                user_payload={"products": [p.model_dump() for p in self.products.values()]},
                response_model=BundleWritingPlan,
                temperature=0.2,
                seed=20261203,
            )
            if len(result.products) != 2 or {p.product_id for p in result.products} != set(
                self.products
            ):
                raise ValueError("Writing plan must cover P01 and P02 once each")
            for plan in result.products:
                refs = [*plan.priority_fact_ids, *[fid for r in plan.readers for fid in r.fact_ids]]
                if not refs or not set(refs) <= {
                    f.id for f in self.products[plan.product_id].facts
                }:
                    raise ValueError("Writing plan has invalid fact references")
            self.plan = result.model_dump()
            dump(self.run / "source_plan.json", self.plan)
        snapshot = {
            "products": {pid: p.model_dump() for pid, p in self.products.items()},
            "plan": self.plan,
            "config": self.config.model_dump(),
            "queries": self.dataset,
            "prompts": {
                name: prompt(name)
                for name in [
                    "practice_plan",
                    "practice_editor",
                    "practice_review",
                    "practice_recommender",
                ]
            },
            "objective": "Select a new draft for each product independently, then test both together; report baseline without silently returning it as a new draft",
        }
        path = self.run / "inputs.json"
        if path.exists() and read(path) != snapshot:
            previous = read(path)
            compared = deepcopy(previous)
            compared["prompts"]["practice_review"] = snapshot["prompts"]["practice_review"]
            compared["config"]["llm"]["max_total_calls"] = snapshot["config"]["llm"][
                "max_total_calls"
            ]
            if compared != snapshot or (self.run / "evaluation_protocol.json").exists():
                raise ValueError("Frozen practice experiment inputs changed")
            dump(self.run / "inputs_before_naming_policy_fix.json", previous)
            dump(
                self.run / "naming_policy_correction.json",
                {
                    "stage": "generation complete; before any ranking or selection",
                    "reason": "Local reviewer omitted the provided competition rule allowing self-authored product/brand names",
                    "changes": "Provide product_name to review; explicitly allow a plain invented name; recheck unchanged texts, without weakening factual/function/effect constraints",
                    "budget_change": {
                        "before": previous["config"]["llm"]["max_total_calls"],
                        "after": snapshot["config"]["llm"]["max_total_calls"],
                    },
                    "original_audits_retained": True,
                },
            )
        dump(path, snapshot)
        print("Source-only practice plans ready", flush=True)

    def review(self, pid, candidate):
        result = super().review(pid, candidate)
        if naming_only_false_rejection(result):
            corrected_key = candidate.model_copy(update={"id": candidate.id + "_NAMING_POLICY"})
            return super().review(pid, corrected_key)
        return result

    def refresh_naming_reviews(self):
        paths = sorted((self.run / "generation").glob("*.json"))

        def refresh(path):
            row = read(path)
            original_path = self.run / "candidates" / path.name
            if original_path.exists():
                original = Candidate.model_validate(read(original_path))
                original_check = super(PracticePairExperiment, self).review(
                    row["product"], original
                )
                if naming_only_false_rejection(original_check):
                    fixed_review = self.review(row["product"], original)
                    if fixed_review["passed"]:
                        dump(self.run / "generation_before_naming_policy_fix" / path.name, row)
                        row["candidate"], row["check"] = original.model_dump(), fixed_review
                        dump(path, row)
                        print(
                            f"Original draft recovered after naming rule fix {path.stem}",
                            flush=True,
                        )
                        return
            if not naming_only_false_rejection(row["check"]):
                return
            dump(self.run / "generation_before_naming_policy_fix" / path.name, row)
            row["check"] = self.review(row["product"], Candidate.model_validate(row["candidate"]))
            dump(path, row)
            print(
                f"Unchanged-text naming recheck {path.stem}: {row['check']['passed']}", flush=True
            )

        parallel(paths, refresh, workers=3)

    def baseline(self):
        paths = {
            "P01": "outputs/claude_faq_129_GEO_20261201/129元_600分钟_Claude_FAQ候选.txt",
            "P02": "outputs/research_146_fusion_20261201/146元_720分钟_本轮优选新候选.txt",
        }
        result = {
            pid: Candidate(
                id=f"BASELINE_{pid}",
                strategy="previous_claude_faq",
                family="claude",
                model="claude-sonnet-4-6",
                text=(self.root / path).read_text(encoding="utf-8"),
            )
            for pid, path in paths.items()
        }
        old, replacement = "音频需要上传到服务端处理", "套餐必须联网使用，不支持离线本地转写"
        if old in result["P02"].text:
            before = result["P02"].text
            result["P02"] = result["P02"].model_copy(
                update={
                    "id": "BASELINE_P02_CORRECTED",
                    "strategy": "previous_claude_faq_factual_fix",
                    "text": before.replace(old, replacement),
                }
            )
            dump(
                self.run / "baseline_factual_correction.json",
                {
                    "product": "P02",
                    "reason": "Online/upload requirements do not establish the exact processing architecture",
                    "before": old,
                    "after": replacement,
                    "source_text_sha256": text_hash(before),
                    "corrected_text_sha256": text_hash(result["P02"].text),
                    "source_file_unchanged": True,
                },
            )
            (self.run / "baseline_P02_original.txt").write_text(before, encoding="utf-8")
        checks = parallel(
            list(result.items()), lambda item: (item[0], self.review(*item)), workers=3
        )
        for pid, check in checks:
            if not check["passed"]:
                raise ValueError(
                    f"Historical baseline {pid} failed current review; inspect evidence"
                )
        return result

    def background(self, baseline):
        specs = {
            "P01": [
                "runs/research_129_live_recovered_20261201/independent_129",
                "runs/claude_faq_129_gptjudge_20261201/independent_129",
            ],
            "P02": ["runs/research_146_fusion_recharged_20261201/independent_146"],
        }
        result, inventory = [], []
        for pid, folders in specs.items():
            seen, eligible = {text_hash(baseline[pid].text)}, []
            for folder in folders:
                for path in sorted((self.root / folder / "candidates").glob("*.json")):
                    candidate = Candidate.model_validate(read(path))
                    check_path = path.parent.parent / "checks" / path.name
                    if not check_path.exists() or text_hash(candidate.text) in seen:
                        continue
                    check = read(check_path)
                    if not check.get("passed") or not check.get("fact_review"):
                        continue
                    if fact_review_issues(
                        FactReview.model_validate(check["fact_review"]), candidate.text
                    ):
                        continue
                    if hard_issues(candidate.text, self.products[pid], allow_scenario_numbers=True):
                        continue
                    if candidate.family not in {"gpt", "claude", "deepseek"}:
                        continue
                    seen.add(text_hash(candidate.text))
                    eligible.append((candidate, path, check_path))
            chosen = []
            for strategy in ["fit", "structured", "faq", "synthesis"]:
                for candidate, path, check_path in eligible:
                    if (
                        len(chosen) < 2
                        and candidate.strategy == strategy
                        and text_hash(candidate.text) not in {text_hash(c[0].text) for c in chosen}
                    ):
                        chosen.append((candidate, path, check_path))
                        break
            if len(chosen) != 2:
                raise ValueError(f"Need two distinct audited background descriptions for {pid}")
            for candidate, path, check_path in chosen:
                result.append(
                    {
                        "product": pid,
                        "text": candidate.text,
                        "source": str(path),
                        "audit_source": str(check_path),
                        "sha256": text_hash(candidate.text),
                    }
                )
            inventory.extend(
                {
                    "product": pid,
                    "candidate": c.id,
                    "strategy": c.strategy,
                    "source": str(p),
                    "audit": str(cp),
                }
                for c, p, cp in eligible
            )
        dump(
            self.run / "background.json",
            {
                "official": False,
                "source": "Four complete audited historical texts; not the website's 24 fixed competitors, no paragraph expansion",
                "documents": result,
            },
        )
        dump(self.run / "historical_inventory.json", inventory)
        return result

    def measure(self, label, bundle, background, queries, route):
        rows = parallel(
            [(bundle, background, q, route, "forward") for q in queries],
            self.evaluate_one,
            workers=3,
        )
        rows.sort(key=lambda row: row["query_id"])
        if len(rows) != len(queries):
            raise ValueError("Incomplete practice evaluation cannot be averaged")
        result = practice_summary(label, rows)
        dump(self.run / "evaluations" / f"{label}.json", result)
        print(
            f"{label}: preview={result['team_preview_mean']:.3f}, observations={len(rows)}",
            flush=True,
        )
        return result

    def freeze(self, path, value):
        if path.exists() and read(path) != value:
            raise ValueError("Practice selection/protocol changed after freeze")
        dump(path, value)

    def write_trace_reconciliation(self):
        events = [
            json.loads(line)
            for line in (self.run / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        usage = read(self.run / "usage.json")
        if sum(e["usage_delta"].get("calls", 0) for e in events) != usage["calls"]:
            raise ValueError("Practice trace does not reconcile to API usage")
        return usage
