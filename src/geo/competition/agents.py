from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

from geo.competition.models import (
    THEMES,
    CompetitionConfig,
    CompetitionProduct,
    ContentReview,
    FactReview,
    QueryDataset,
    Scenario,
    ScenarioSet,
)
from geo.competition.validation import fact_review_issues, hard_issues
from geo.services.llm import BudgetExceeded, LLMError, LLMProvider

PROMPT_ROOT = Path(__file__).with_name("prompts")


def prompt(name: str) -> str:
    return (PROMPT_ROOT / f"{name}.md").read_text(encoding="utf-8")


class CompetitionAgents:
    """Role prompts share a budgeted provider, but never conversation state."""

    def __init__(self, llm: LLMProvider, config: CompetitionConfig):
        self.llm = llm
        self.config = config
        self.intent_attempts: list[dict] = []

    def call(self, role, payload, model, *, seed=None, controller_feedback=""):
        return self.llm.generate_structured(
            system_prompt=prompt(role)
            + (
                "\n控制器协议校验反馈："
                + controller_feedback
                + "。同一产品的多个依据必须写入同一个reason，不能拆成多个推荐条目。请重新输出完整列表。"
                if controller_feedback
                else ""
            ),
            user_payload=payload,
            response_model=model,
            temperature=0.2 if role in {"editor", "intent"} else 0,
            seed=self.config.split_seed if seed is None else seed,
        )

    def intents(self) -> QueryDataset:
        payload = {"themes": THEMES}
        for attempt in range(2):
            result = self.call("intent", payload, ScenarioSet)
            record = {"attempt": attempt, "response": result.model_dump()}
            self.intent_attempts.append(record)
            try:
                rows = split_scenarios(result.scenarios, self.config.split_seed)
                dataset = QueryDataset(scenarios=rows, source="generated_local_scenarios")
                validate_neutral_queries(dataset)
                return dataset
            except ValueError as exc:
                record["error"] = str(exc)
                payload = {
                    "themes": THEMES,
                    "previous": result.model_dump(),
                    "quality_feedback": str(exc),
                }
        raise ValueError("两轮场景生成均未满足类别、去重和整组隔离要求")

    def verify(
        self,
        product: CompetitionProduct,
        text: str,
        *,
        allow_scenario_numbers: bool = False,
    ) -> dict:
        # Opt-in delegates hypothetical quantities to semantic review; it never
        # accepts numbers as new product facts or skips the 16-fact audit.
        issues = hard_issues(text, product, allow_scenario_numbers=allow_scenario_numbers)
        result = {
            "passed": False,
            "hard_issues": issues,
            "fact_review": None,
            "content_reviews": [],
        }
        if issues:
            return result
        payload = {
            "facts": [f.model_dump() for f in product.facts],
            "original_copy": product.original_copy,
            "text": text,
            "candidate_sentences": {
                f"S{index:03d}": sentence.strip()
                for index, sentence in enumerate(re.findall(r"[^。！？；\n]+[。！？；]?", text), 1)
                if sentence.strip()
            },
        }

        def bind_evidence(review):
            for row in review.facts:
                if row.evidence_ids:
                    row.excerpts = [
                        payload["candidate_sentences"].get(sid, "") for sid in row.evidence_ids
                    ]
            return review

        try:
            fact_review = bind_evidence(self.call("fact_review", payload, FactReview))
        except BudgetExceeded:
            raise
        except LLMError:
            issues.append("事实审核未返回有效结论")
            result["review_unavailable"] = True
            return result
        result["fact_review"] = fact_review.model_dump()
        result["fact_review_attempts"] = [fact_review.model_dump()]
        invalid_evidence = [
            row.fact_id
            for row in fact_review.facts
            if not row.excerpts
            or any(not excerpt.strip() or excerpt not in text for excerpt in row.excerpts)
        ]
        if invalid_evidence:
            try:
                fact_review = bind_evidence(
                    self.call(
                        "fact_review",
                        {
                            **payload,
                            "evidence_feedback": {
                                "invalid_fact_ids": invalid_evidence,
                                "instruction": "前次摘录不是text字段的实际子串。只从text逐字复制证据；不要复制facts或original_copy，也不要自行改写证据。请重新核查完整候选及所有主张。",
                            },
                        },
                        FactReview,
                    )
                )
                result["fact_review_attempts"].append(fact_review.model_dump())
                result["fact_review"] = fact_review.model_dump()
            except BudgetExceeded:
                raise
            except LLMError:
                issues.append("证据纠正未返回有效审核结论")
                result["review_unavailable"] = True
                return result
        issues.extend(fact_review_issues(fact_review, text))
        if issues:
            return result
        for index in range(2):
            # Distinct request/seed, no previous verdict. Invalid responses are NOT valid allows.
            try:
                review = self.call(
                    "content_review",
                    {**payload, "independent_review": index + 1},
                    ContentReview,
                    seed=self.config.split_seed + index,
                )
            except BudgetExceeded:
                raise
            except LLMError:
                result["content_reviews"].append({"valid": False, "error": "LLMError"})
                continue
            result["content_reviews"].append(review.model_dump())
            if review.allow and not review.issues:
                result["passed"] = True
                break
        if not result["passed"] and all(
            not r.get("valid", True) for r in result["content_reviews"]
        ):
            result["review_unavailable"] = True
        return result


def validate_neutral_queries(dataset: QueryDataset) -> None:
    for q in dataset.scenarios:
        if re.search(r"(?:这个|该|这款|本)(?:套餐|产品|软件|服务)|\bt[1-4]\b", q.query, re.I):
            raise ValueError(f"{q.id}: Query 必须模拟品牌中立的多产品选购需求")
    for index, left in enumerate(dataset.scenarios):
        for right in dataset.scenarios[index + 1 :]:
            if left.split != right.split and near_duplicate(left.query, right.query):
                raise ValueError(f"{left.id}/{right.id}: 高度近似Query不能跨集合")


def near_duplicate(left: str, right: str) -> bool:
    def grams(text):
        text = re.sub(r"[^\w\u4e00-\u9fff]", "", text.lower())
        return {text[i : i + 2] for i in range(len(text) - 1)}

    a, b = grams(left), grams(right)
    return bool(a and b) and len(a & b) / len(a | b) >= 0.7


def split_scenarios(scenarios: list[Scenario], seed: int) -> list[Scenario]:
    """Union explicit/lexically near groups, then solve 3/1/1 quotas per theme."""
    rows = [q.model_copy(deep=True) for q in scenarios]
    if len(rows) != 30 or {q.theme for q in rows} != set(THEMES):
        raise ValueError("必须覆盖六类、共30条需求")
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, left in enumerate(rows):
        for j in range(i + 1, len(rows)):
            right = rows[j]
            if left.group_id == right.group_id or near_duplicate(left.query, right.query):
                parent[root(j)] = root(i)
    grouped: dict[int, list[Scenario]] = {}
    for i, row in enumerate(rows):
        grouped.setdefault(root(i), []).append(row)
    if any(len({q.theme for q in group}) != 1 for group in grouped.values()):
        raise ValueError("近义组跨主题，请生成主题独立的需求")
    rng = random.Random(seed)
    for theme in THEMES:
        groups = [group for group in grouped.values() if group[0].theme == theme]
        rng.shuffle(groups)
        capacities = {"opt": 3, "val": 1, "test": 1}

        def assign(index, groups, capacities):
            if index == len(groups):
                return all(v == 0 for v in capacities.values())
            group = groups[index]
            for split in capacities:
                if capacities[split] >= len(group):
                    capacities[split] -= len(group)
                    for row in group:
                        row.split = split
                        row.group_id = group[0].id
                    if assign(index + 1, groups, capacities):
                        return True
                    capacities[split] += len(group)
            return False

        if not assign(0, groups, capacities):
            raise ValueError(f"{theme} 不能按近义整组分配3/1/1；需增加不同需求")
    return rows


def prompt_hashes() -> dict[str, str]:
    return {
        path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PROMPT_ROOT.glob("*.md"))
    }
