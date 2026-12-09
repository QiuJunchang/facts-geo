from __future__ import annotations

from geo.models import Candidate, Fact, Observation, ScoringConfig
from geo.services.evidence import clauses, normalize, supported, tokens


class JointScorer:
    """Versioned local proxy definition; no claim to reproduce an unknown official rubric."""

    def __init__(self, config: ScoringConfig):
        self.config = config

    def score(
        self, observation: Observation, candidate: Candidate, facts: list[Fact]
    ) -> Observation:
        item = observation.model_copy(deep=True)
        item.reason_length = len(item.reason)
        item.fact_hits = [
            f.id
            for f in facts
            if normalize(f.text) in normalize(item.reason)
            and normalize(f.text) in normalize(candidate.text)
        ]
        if not item.listed and item.rank_status == "ok":
            item.reason_score = 0
            item.reason_score_source = "not_listed"
        elif not item.reason.strip():
            item.reason_score = None
            item.reason_score_source = "missing"
        elif self.config.reason_mode == "length":
            item.reason_score = min(1, len(item.reason) / self.config.reason_length_scale)
            item.reason_score_source = "configured_length_proxy"
        elif self.config.reason_mode == "provided":
            item.reason_score_source = "provided" if item.reason_score is not None else "missing"
        else:
            # Each reason clause must be grounded in both the original ledger and current copy.
            claims = clauses(item.reason)
            support = sum(
                supported(c, [f.text for f in facts]) and supported(c, [candidate.text])
                for c in claims
            ) / max(1, len(claims))
            query_tokens = tokens(item.query)
            relevance = len(query_tokens & tokens(item.reason)) / max(1, len(query_tokens))
            relevant_facts = [f for f in facts if tokens(f.text) & query_tokens]
            coverage = sum(f.id in item.fact_hits for f in relevant_facts) / max(
                1, len(relevant_facts)
            )
            item.reason_metrics = {"support": support, "relevance": relevance, "coverage": coverage}
            item.reason_score = support * (relevance + coverage) / 2
            item.reason_score_source = "deterministic_grounded_proxy_v1"
        item.joint_score = None
        if item.rank_status == "ok" and item.reason_score is not None:
            rank_score = 1 / item.rank if item.listed and item.rank else 0
            a, b = self.config.rank_weight, self.config.reason_weight
            if self.config.combination == "weighted_sum":
                item.joint_score = a * rank_score + b * item.reason_score
            else:
                item.joint_score = rank_score**a * item.reason_score**b
        return item
