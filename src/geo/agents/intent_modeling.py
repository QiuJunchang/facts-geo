from __future__ import annotations

import hashlib
import random
import re

from geo.models import (
    AppConfig,
    Fact,
    Intent,
    IntentList,
    Product,
    QueryPlan,
    Split,
    Stage,
)
from geo.services.evidence import normalize, tokens
from geo.services.llm import LLMProvider
from geo.services.prompting import PromptLibrary


class IntentModelingAgent:
    """Builds the hidden-demand proxy set from facts and public needs."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        prompts: PromptLibrary,
        config: AppConfig,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config

    def run(self, product: Product, facts: list[Fact]) -> tuple[list[Intent], QueryPlan]:
        if product.public_needs:
            intents = self._heuristic_intents(product, facts)
        elif self.config.llm.provider == "fake":
            intents = []
        else:
            payload = {
                "query_style": self.config.pipeline.query_style,
                "product": product.model_dump(),
                "facts": [fact.model_dump() for fact in facts],
            }
            self.generation_attempts = []
            for attempt in range(2):
                result = self.llm.generate_structured(
                    system_prompt=self.prompts.load("intent_modeling"),
                    user_payload=payload,
                    response_model=IntentList,
                    temperature=self.config.llm.temperature,
                    seed=self.config.llm.seed,
                )
                intents = result.intents
                verdict = {
                    "attempt": attempt + 1,
                    "intents": result.model_dump(mode="json"),
                    "error": None,
                }
                self.generation_attempts.append(verdict)
                try:
                    if (
                        self.config.pipeline.query_style == "scenario_recommendation"
                        and not product.document_mode
                    ):
                        self._validate_scenario_queries(product, intents)
                    break
                except ValueError as exc:
                    verdict["error"] = str(exc)
                    if attempt:
                        raise
                    payload = {
                        **payload,
                        "repair_feedback": str(exc),
                        "previous_intents": result.model_dump(mode="json"),
                        "repair_instruction": "重新生成完整问题集合。不得用这个套餐、该服务、本套餐等目标指代表达；写成用户比较不同服务的场景。",
                    }
        intents = self._ensure_minimum(product, facts, intents)
        intents = self._validate_references(facts, intents)
        intents = self._group_queries(intents)
        intents = self._assign_splits(intents, self.config.pipeline.split_seed)
        return intents, self._query_plan(intents)

    @staticmethod
    def _validate_scenario_queries(product: Product, intents: list[Intent]) -> None:
        """Guard against confirmation questions masquerading as recommendation tasks."""
        for intent in intents:
            query = intent.query
            if (
                re.search(r"(?:这个|该|这款|本)(?:套餐|产品|软件|服务)", query)
                or product.product_id in query
            ):
                raise ValueError(
                    f"query {intent.id} assumes a known target: {query}; generate an independent user scenario"
                )
            if not any(
                word in query
                for word in (
                    "比较",
                    "推荐",
                    "哪些",
                    "哪款",
                    "方案",
                    "选择",
                    "对比",
                    "各平台",
                    "各服务",
                    "各套餐",
                )
            ):
                raise ValueError(f"query {intent.id} lacks a service comparison or choice task")

    def _heuristic_intents(self, product: Product, facts: list[Fact]) -> list[Intent]:
        intents: list[Intent] = []
        for index, query in enumerate(
            (item.strip() for item in product.public_needs if item.strip()),
            start=1,
        ):
            intents.append(
                Intent(
                    id=f"Q{index:02d}",
                    query=query,
                    stage=self._stage(query),
                    fact_ids=self._matching_fact_ids(query, facts),
                )
            )
        return intents

    def _ensure_minimum(
        self,
        product: Product,
        facts: list[Fact],
        intents: list[Intent],
    ) -> list[Intent]:
        intents = list(intents)
        fallbacks = [
            (f"{product.category or product.name}有哪些选择", Stage.EXPLORE),
            (f"选择{product.name}时应关注什么", Stage.SELECT),
            (f"推荐一款适合当前需求的{product.category or product.name}", Stage.DECIDE),
        ]
        index = len(intents) + 1
        while len(intents) < 3:
            query, stage = fallbacks[len(intents) % len(fallbacks)]
            intents.append(
                Intent(
                    id=f"Q{index:02d}",
                    query=query,
                    stage=stage,
                    fact_ids=[fact.id for fact in facts[:3]],
                )
            )
            index += 1
        return intents

    @staticmethod
    def _validate_references(facts: list[Fact], intents: list[Intent]) -> list[Intent]:
        ids = [intent.id for intent in intents]
        if len(ids) != len(set(ids)):
            raise ValueError("intent ids must be unique")
        known = {fact.id for fact in facts}
        for intent in intents:
            unknown = set(intent.fact_ids) - known
            if unknown:
                raise ValueError(f"intent {intent.id} references unknown facts: {sorted(unknown)}")
        return intents

    @staticmethod
    def _assign_splits(intents: list[Intent], seed: int) -> list[Intent]:
        copied = [intent.model_copy(deep=True) for intent in intents]
        groups: dict[str, list[Intent]] = {}
        for intent in copied:
            groups.setdefault(intent.group_id or intent.id, []).append(intent)
        keys = sorted(groups)
        random.Random(seed).shuffle(keys)
        total = len(keys)
        if total < 3:
            raise ValueError("at least three distinct query groups are required for opt/val/test")
        n_test = max(1, round(total * 0.2))
        n_val = max(1, round(total * 0.2))
        n_opt = max(1, total - n_test - n_val)
        assignments = ([Split.OPT] * n_opt + [Split.VAL] * n_val + [Split.TEST] * n_test)[:total]
        while len(assignments) < total:
            assignments.append(Split.OPT)
        for key, split in zip(keys, assignments, strict=True):
            for intent in groups[key]:
                intent.split = split
        return sorted(copied, key=lambda item: item.id)

    @staticmethod
    def _group_queries(intents: list[Intent]) -> list[Intent]:
        def canonical(text: str) -> str:
            for a, b in (
                ("转录", "转写"),
                ("转写成文字", "转写"),
                ("怎么", "如何"),
                ("多人会议", "多人"),
            ):
                text = text.replace(a, b)
            return normalize(text)

        unique = list({canonical(i.query): i for i in reversed(intents)}.values())
        parent = list(range(len(unique)))

        def root(index: int) -> int:
            while parent[index] != index:
                index = parent[index]
            return index

        for i, left in enumerate(unique):
            for j in range(i):
                right = unique[j]
                a, b = tokens(canonical(left.query)), tokens(canonical(right.query))
                similarity = len(a & b) / max(1, len(a | b))
                if (left.group_id and left.group_id == right.group_id) or similarity >= 0.65:
                    parent[root(i)] = root(j)
        for i, intent in enumerate(unique):
            representative = canonical(unique[root(i)].query)
            intent.group_id = "g_" + hashlib.sha256(representative.encode()).hexdigest()[:12]
            if any(w in intent.query for w in ("比较", "对比", "权衡", "取舍")):
                intent.intent_type = "comparison"
            elif any(w in intent.query for w in ("推荐", "哪款", "哪个")):
                intent.intent_type = "recommendation"
            elif any(w in intent.query for w in ("限制", "最多", "多少", "能否", "可否")):
                intent.intent_type = "limitation"
            elif intent.stage == Stage.DECIDE:
                intent.intent_type = "recommendation"
            elif intent.stage == Stage.EXPLORE:
                intent.intent_type = "definition"
            elif any(w in intent.query for w in ("选择", "比较", "区别")):
                intent.intent_type = "comparison"
        return unique

    @staticmethod
    def _query_plan(intents: list[Intent]) -> QueryPlan:
        values = {"opt": [], "val": [], "test": []}
        for intent in intents:
            values[intent.split.value].append(intent.id)
        return QueryPlan(**values)

    @staticmethod
    def _stage(query: str) -> Stage:
        if any(token in query for token in ("比较", "对比", "权衡", "取舍")):
            return Stage.SELECT
        if any(token in query for token in ("推荐", "哪个", "哪款", "最好")):
            return Stage.DECIDE
        if any(token in query for token in ("有哪些", "介绍", "了解", "是什么")):
            return Stage.EXPLORE
        return Stage.SELECT

    @staticmethod
    def _matching_fact_ids(query: str, facts: list[Fact]) -> list[str]:
        compact = re.sub(r"\s+", "", query)
        ngrams = {compact[index : index + 2] for index in range(max(0, len(compact) - 1))}
        ranked: list[tuple[int, str]] = []
        for fact in facts:
            score = sum(1 for token in ngrams if token and token in fact.text)
            ranked.append((score, fact.id))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        selected = [fact_id for score, fact_id in ranked[:4] if score > 0]
        return selected or [fact.id for fact in facts[:2]]
