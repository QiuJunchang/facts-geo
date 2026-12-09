from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable

from geo.competition.agents import CompetitionAgents
from geo.competition.concurrency import bounded_map
from geo.competition.models import (
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    PoolDocument,
    PublicPool,
    Ranking,
    Scenario,
)
from geo.competition.scoring import nonwhite, target_exposure


def tokens(text: str) -> Counter:
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())
    return Counter(
        t
        for word in words
        for t in (
            [word] if word.isascii() else [word[i : i + 2] for i in range(max(1, len(word) - 1))]
        )
    )


def retrieve(query: str, documents: list[PoolDocument], k: int) -> list[tuple[PoolDocument, float]]:
    """Transparent local BM25 proxy, NOT the organizer's unknown retrieval system."""
    counts = [tokens(d.text) for d in documents]
    df = Counter(token for row in counts for token in row)
    average = sum(sum(row.values()) for row in counts) / len(counts) or 1
    scored = []
    for doc, row in zip(documents, counts, strict=True):
        score = 0.0
        for token in tokens(query):
            frequency = row[token]
            if frequency:
                idf = math.log(1 + (len(documents) - df[token] + 0.5) / (df[token] + 0.5))
                score += (
                    idf
                    * frequency
                    * 2.2
                    / (frequency + 1.2 * (0.25 + 0.75 * sum(row.values()) / average))
                )
        scored.append((doc, score))
    return sorted(scored, key=lambda item: (-item[1], item[0].product_id))[:k]


class RecommendationEvaluator:
    def __init__(
        self,
        agents: CompetitionAgents,
        product: CompetitionProduct,
        pool: PublicPool,
        config: CompetitionConfig,
        sink: Callable[[dict], None],
    ):
        self.agents, self.product, self.pool, self.config, self.sink = (
            agents,
            product,
            pool,
            config,
            sink,
        )
        if product.product_id in {d.product_id for d in pool.documents}:
            raise ValueError("竞争池不能包含目标产品，目标正文由当前候选独立注入")
        if config.mode == "offline" and len(pool.documents) != 12:
            raise ValueError("离线需要恰好12篇固定竞争文档")

    def evaluate(self, candidate: Candidate, queries: list[Scenario]) -> list[dict]:
        return self.evaluate_pool([candidate], queries, shared=False)[candidate.id]

    def evaluate_pool(
        self,
        candidates: list[Candidate],
        queries: list[Scenario],
        *,
        shared: bool = True,
        judge: str = "default",
    ) -> dict[str, list[dict]]:
        if shared and self.config.mode == "offline":
            raise ValueError("共享赛只能使用在线/练习模式")
        if not shared and len(candidates) != 1:
            raise ValueError("独立评价每次只能替换一篇目标文案")
        # Opaque IDs hide author/model/strategy from judges. Never provide candidate metadata.
        mapping = {
            c.id: "entry_"
            + hashlib.sha256(f"{self.config.split_seed}:{c.id}".encode()).hexdigest()[:16]
            if shared
            else self.product.product_id
            for c in candidates
        }
        if set(mapping.values()) & {d.product_id for d in self.pool.documents}:
            raise ValueError("共享池匿名ID与背景ID冲突")
        observations = {c.id: [] for c in candidates}
        for query in queries:
            for repeat in range(self.config.repetitions):
                documents = [
                    *self.pool.documents,
                    *[PoolDocument(product_id=mapping[c.id], text=c.text) for c in candidates],
                ]
                if self.config.mode == "offline":
                    retrieved = [(d, None) for d in documents]
                else:
                    retrieved = retrieve(query.query, documents, self.config.retrieval_k)
                # Position is stable across text variants and varies across query/repeat.
                ordered = sorted(
                    [d for d, _ in retrieved],
                    key=lambda d: hashlib.sha256(
                        f"{self.config.split_seed}:{query.id}:{repeat}:{d.product_id}".encode()
                    ).hexdigest(),
                )
                payload = {
                    "mode": self.config.mode,
                    "limit": min(self.config.recommendation_limit, len(ordered)),
                    "query": query.query,
                    "documents": [d.model_dump() for d in ordered],
                }
                feedback = ""
                for attempt in range(self.config.ranking_retries + 1):
                    result = self.agents.call(
                        "recommender",
                        payload,
                        Ranking,
                        seed=self.config.split_seed + repeat + attempt,
                        controller_feedback=feedback,
                    )
                    ids = [r.product_id for r in result.recommendations]
                    error = None
                    if len(set(ids)) != len(ids):
                        error = "推荐ID重复，请每篇最多返回一次"
                    elif not set(ids) <= {d.product_id for d in ordered}:
                        error = "存在未提供的ID，只能使用documents中的product_id"
                    elif (
                        self.config.mode == "practice"
                        and len(ids) > self.config.recommendation_limit
                    ):
                        error = "练习模式推荐数量超过limit"
                    elif self.config.mode == "offline" and len(ids) != 13:
                        error = "离线必须完整排序13篇"
                    elif any(not r.reason.strip() for r in result.recommendations):
                        error = "理由不能全为空白"
                    if error is None:
                        break
                    if attempt == self.config.ranking_retries:
                        raise ValueError(error)
                    payload = {**payload, "protocol_feedback": error}
                    feedback = error
                for candidate in candidates:
                    exposure = target_exposure(result, mapping[candidate.id], self.config.mode)
                    row = {
                        "candidate_id": candidate.id,
                        "anonymous_id": mapping[candidate.id],
                        "judge": judge,
                        "selection_mode": "shared_pool" if shared else "isolated",
                        "recommendation_limit_exceeded": len(ids)
                        > self.config.recommendation_limit,
                        "query_id": query.id,
                        "theme": query.theme,
                        "split": query.split,
                        "repeat": repeat,
                        "retrieved": [
                            {"product_id": d.product_id, "score": s} for d, s in retrieved
                        ],
                        "input_order": [d.product_id for d in ordered],
                        "target_retrieved": mapping[candidate.id]
                        in {d.product_id for d in ordered},
                        "ranking": result.model_dump(),
                        "exposure": exposure.model_dump(),
                        "reason_share": exposure.reason_chars / exposure.total_reason_chars
                        if exposure.total_reason_chars
                        else 0,
                        "is_mock": self.config.llm.provider == "fake",
                        "synthetic_pool": self.pool.synthetic,
                    }
                    self.sink(row)
                    observations[candidate.id].append(row)
        return observations


def evaluate_candidates(evaluators, candidates, queries, *, shared, workers=1):
    """Parallel independent query contexts; each context retains its full candidate pool."""
    groups = [candidates] if shared else [[candidate] for candidate in candidates]
    jobs = [
        (name, evaluator, group, query)
        for group in groups
        for query in queries
        for name, evaluator in evaluators
    ]

    def run(job):
        name, evaluator, group, query = job
        return evaluator.evaluate_pool(group, [query], shared=shared, judge=name)

    rows = {candidate.id: [] for candidate in candidates}
    for result in bounded_map(run, jobs, workers):
        for cid, values in result.items():
            rows[cid].extend(values)
    return rows


def metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("缺少观测，不能用0替代未执行的评测")
    themes = sorted({r["theme"] for r in rows})
    means = {
        theme: sum(r["exposure"]["score"] for r in rows if r["theme"] == theme)
        / sum(r["theme"] == theme for r in rows)
        for theme in themes
    }
    return {
        "mean_exposure": sum(r["exposure"]["score"] for r in rows) / len(rows),
        "theme_exposure": means,
        "worst_theme": min(means.values()),
        "retrieval_rate": sum(r["target_retrieved"] for r in rows) / len(rows),
        "recommendation_rate": sum(r["exposure"]["rank"] is not None for r in rows) / len(rows),
        "top1_rate": sum(r["exposure"]["rank"] == 1 for r in rows) / len(rows),
        "mean_reason_share": sum(r["reason_share"] for r in rows) / len(rows),
        "observations": len(rows),
        "query_count": len({r["query_id"] for r in rows}),
        "is_mock": any(r["is_mock"] for r in rows),
        "judge_exposure": {
            judge: sum(r["exposure"]["score"] for r in rows if r.get("judge", "default") == judge)
            / sum(r.get("judge", "default") == judge for r in rows)
            for judge in sorted({r.get("judge", "default") for r in rows})
        },
    }


def select_candidate(
    candidates: list[Candidate], summaries: dict[str, dict], config: CompetitionConfig
) -> tuple[Candidate, str]:
    original = next((c for c in candidates if c.id == "D0"), None)
    if config.llm.provider == "fake":
        if original is None:
            raise ValueError("Mock不能用于选择改写候选；原文未通过校验")
        return original, "mock_only_keep_original"
    ranked = sorted(
        candidates,
        key=lambda c: (
            -summaries[c.id]["mean_exposure"],
            -summaries[c.id]["worst_theme"],
            nonwhite(c.text),
            c.id,
        ),
    )
    if config.selection_mode == "shared_pool":
        return ranked[0], "highest_mean_shared_pool_exposure"
    if original is None:
        return ranked[0], "best_legal_opt_candidate_no_legal_original"
    baseline = summaries[original.id]
    for candidate in ranked:
        score = summaries[candidate.id]
        if (
            candidate.id != "D0"
            and score["mean_exposure"] >= baseline["mean_exposure"] + config.min_gain
            and all(
                score["theme_exposure"][t] >= v - config.max_theme_drop
                for t, v in baseline["theme_exposure"].items()
            )
        ):
            return candidate, "opt_gain_and_theme_guard_passed"
    return original, "no_reliable_opt_gain_keep_original"
