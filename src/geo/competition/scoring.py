from __future__ import annotations

from .models import Exposure, Mode, Ranking


def nonwhite(text: str) -> int:
    return sum(not ch.isspace() for ch in text)


def exposure_scores(ranking: Ranking, mode: Mode) -> dict[str, Exposure]:
    """Official arithmetic, including all returned reasons in the denominator."""
    rows = ranking.recommendations
    ids = [r.product_id for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("推荐 ID 重复，不能计分")
    if any(nonwhite(r.reason) == 0 for r in rows):
        raise ValueError("推荐理由不能为空白")
    if mode == "offline" and len(rows) != 13:
        raise ValueError("离线必须完整排序 13 篇并为每篇提供理由")
    n = 13 if mode == "offline" else len(rows)
    total = sum(nonwhite(r.reason) for r in rows)
    return {
        row.product_id: Exposure(
            product_id=row.product_id,
            rank=rank,
            reason=row.reason,
            reason_chars=nonwhite(row.reason),
            total_reason_chars=total,
            n=n,
            score=100 * n * nonwhite(row.reason) / total / rank,
        )
        for rank, row in enumerate(rows, 1)
    }


def target_exposure(ranking: Ranking, product_id: str, mode: Mode) -> Exposure:
    scores = exposure_scores(ranking, mode)
    return scores.get(
        product_id,
        Exposure(
            product_id=product_id,
            rank=None,
            reason="",
            reason_chars=0,
            total_reason_chars=sum(nonwhite(r.reason) for r in ranking.recommendations),
            n=13 if mode == "offline" else len(ranking.recommendations),
            score=0,
        ),
    )


def aggregate_online(
    answers: dict[str, Ranking], query_ids: list[str], owned_product_ids: set[str]
) -> float:
    """query_ids is the FULL 30*m universe; absent answers contribute zero."""
    if not query_ids or len(query_ids) % 30 or len(set(query_ids)) != len(query_ids):
        raise ValueError("在线查询全集必须为 30*m 条唯一 ID")
    if set(answers) - set(query_ids):
        raise ValueError("出现不属于查询全集的回答")
    return sum(
        sum(
            r.score
            for pid, r in exposure_scores(answer, "online").items()
            if pid in owned_product_ids
        )
        for answer in answers.values()
    ) / len(query_ids)


def combined_score(online: float, offline: float) -> float:
    return 0.99 * online + 0.01 * offline
