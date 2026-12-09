from __future__ import annotations

from collections import defaultdict
from statistics import mean, pstdev

from geo.models import AppConfig, Candidate, Decision, Fact, Intent, Observation, QueryPlan, Split
from geo.services.platform import PlatformAdapter
from geo.services.scoring import JointScorer


class Controller:
    def __init__(self, adapter: PlatformAdapter, config: AppConfig) -> None:
        self.adapter = adapter
        self.config = config
        self.scorer = JointScorer(config.scoring)

    def evaluate(
        self,
        *,
        product_id: str,
        candidates: list[Candidate],
        intents: list[Intent],
        plan: QueryPlan,
        split: Split,
        unseal_test: bool = False,
        facts: list[Fact] | None = None,
    ) -> tuple[dict[str, list[Observation]], dict[str, dict]]:
        intent_ids = plan.ids(split, unseal_test=unseal_test)
        by_id = {i.id: i for i in intents}
        if set(intent_ids) - by_id.keys():
            raise ValueError("query plan references unknown intents")
        if any(by_id[i].split != split for i in intent_ids):
            raise ValueError("query plan ids disagree with intent split labels")
        groups: dict[str, set[Split]] = defaultdict(set)
        for intent in intents:
            groups[intent.group_id or intent.id].add(intent.split)
        if any(len(splits) > 1 for splits in groups.values()):
            raise ValueError("query group leakage across splits")
        observations, metrics = {}, {}
        for candidate in candidates:
            items = []
            for intent_id in intent_ids:
                for run in range(1, self.config.pipeline.min_observations + 1):
                    raw = self.adapter.probe(
                        product_id=product_id,
                        candidate=candidate,
                        intent_id=intent_id,
                        query=by_id[intent_id].query,
                        run=run,
                    )
                    if (raw.product_id, raw.candidate_id, raw.intent_id, raw.query, raw.run) != (
                        product_id,
                        candidate.id,
                        intent_id,
                        by_id[intent_id].query,
                        run,
                    ):
                        raise ValueError("observation identity does not match evaluation request")
                    items.append(self.scorer.score(raw, candidate, facts or []))
            observations[candidate.id] = items
            metrics[candidate.id] = self._metrics(
                candidate, items, {i: by_id[i].group_id or i for i in intent_ids}
            )
        return observations, metrics

    def choose(
        self,
        product_id: str,
        candidates: list[Candidate],
        metrics: dict[str, dict],
        incumbent_id: str = "D0",
    ) -> Decision:
        if not candidates:
            raise ValueError("no candidates available")
        baseline = next((c for c in candidates if c.id == incumbent_id), None)
        eligible = [c for c in candidates if metrics[c.id]["scoring_eligible"]]
        reason = "联合代理评分缺失或为 Mock，保留已校验的基线；不宣称优化有效"
        winner = baseline
        if eligible:
            signatures = {tuple(metrics[c.id]["provenance"]) for c in eligible}
            if len(signatures) != 1 or len(eligible) != len(candidates):
                raise ValueError("candidate scoring provenance or availability differs")
            allowed = eligible
            if baseline:
                base = metrics[baseline.id]
                allowed = [
                    c
                    for c in eligible
                    if c.id == baseline.id
                    or (
                        metrics[c.id]["joint_score"] - base["joint_score"]
                        >= self.config.scoring.min_delta
                        and all(
                            metrics[c.id]["clusters"][g]["joint_score"]
                            >= value["joint_score"] - self.config.scoring.max_group_drop
                            for g, value in base["clusters"].items()
                        )
                    )
                ]
            winner = min(
                allowed,
                key=lambda c: (
                    -metrics[c.id]["joint_score"],
                    -metrics[c.id]["worst_group_score"],
                    c.edit_ratio,
                    len(c.text),
                    c.id,
                ),
            )
            reason = "按排名与生成理由的联合代理分选择，检查意图组退化与最小增益"
        if winner is None:
            raise ValueError("no comparable scores and no verified baseline to retain")
        return Decision(
            product_id=product_id,
            candidate_id=winner.id,
            evaluation_complete=False,
            reason=reason,
            metrics=metrics,
        )

    @staticmethod
    def _metrics(candidate: Candidate, items: list[Observation], groups: dict[str, str]) -> dict:
        grouped: dict[str, list[Observation]] = defaultdict(list)
        for item in items:
            grouped[groups[item.intent_id]].append(item)
        complete = bool(items) and all(i.joint_score is not None for i in items)
        clusters = {
            group: {
                "observations": len(values),
                "include_rate": mean(i.listed for i in values),
                "joint_score": mean(i.joint_score for i in values) if complete else None,
            }
            for group, values in grouped.items()
        }
        scores = [v["joint_score"] for v in clusters.values()] if complete else []
        return {
            "candidate_id": candidate.id,
            "observations": len(items),
            "include_rate": mean(i.listed for i in items) if items else None,
            "mrr": mean(1 / i.rank if i.rank else 0 for i in items)
            if items and all(i.rank_status == "ok" for i in items)
            else None,
            "reason_score": mean(i.reason_score for i in items)
            if items and all(i.reason_score is not None for i in items)
            else None,
            "reason_length": mean(i.reason_length for i in items) if items else None,
            "fact_hits": sorted({f for i in items for f in i.fact_hits}),
            "joint_score": mean(scores) if scores else None,
            "worst_group_score": min(scores) if scores else None,
            "std": pstdev(scores) if scores else None,
            "scoring_eligible": complete and not any(i.is_mock for i in items),
            "is_mock": any(i.is_mock for i in items),
            "provenance": sorted(
                {f"{i.source}:{i.context_hash}:{i.generator}:{i.evaluation_version}" for i in items}
            ),
            "clusters": clusters,
        }
