"""Diagnose a website observation without treating it as a new instruction or hidden corpus."""

from __future__ import annotations

import hashlib
import json

from geo.competition.models import Candidate, PublicPool, QueryDataset
from geo.competition.scoring import nonwhite


def analyze_website_feedback(data: dict) -> dict:
    unique_answers = set()
    products = {}
    for pid, item in data["products"].items():
        recs = item["answer"]["recommendations"]
        unique_answers.add(
            hashlib.sha256(
                json.dumps(recs, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
        )
        target = next(r for r in recs if r["candidate_id"] == item["target_candidate_id"])
        rank = next(
            i for i, r in enumerate(recs, 1) if r["candidate_id"] == item["target_candidate_id"]
        )
        chars = nonwhite(target["reason"])
        total = sum(nonwhite(r["reason"]) for r in recs)
        preview = 100 * chars / total / rank
        products[pid] = {
            "gate": item["gate"]["status"],
            "retrieval_hit": item["metrics"]["retrieval_hit"],
            "rank": rank,
            "reason_chars": chars,
            "share": chars / total,
            "reported_score": item["score"],
            "recomputed_preview_score": preview,
            "matches_preview_without_n": abs(preview - item["score"]) < 1e-8,
            "formal_formula_equivalent": preview * len(recs),
        }
    return {
        "query_id": data["query_id"],
        "unique_answer_count": len(unique_answers),
        "products": products,
        "interpretation": "单个公开样本：已过审且已召回，瓶颈在排序；理由份额接近平均。预览分不乘N，不能据此改变正式赛规公式。",
    }


def feedback_fragment_pool(data: dict) -> PublicPool:
    own_ids = {item["target_candidate_id"] for item in data["products"].values()}
    docs = {}
    for item in data["products"].values():
        for row in item["answer"]["recommendations"]:
            if row["candidate_id"] in own_ids:
                continue
            # Evidence quotes are observed facts. AI-generated reasons are NOT competitor source copy.
            docs[row["candidate_id"]] = "\n".join(
                dict.fromkeys(e["quote"] for e in row["evidence"])
            )
    return PublicPool(
        source="测试网站反馈中非本队候选的事实引文片段；不是固定文案全文，也不是完整候选池。两题独立使用该近似背景，不加载另一题的新稿。",
        documents=[
            {"product_id": "local_" + hashlib.sha256(pid.encode()).hexdigest()[:16], "text": text}
            for pid, text in docs.items()
        ],
        synthetic=False,
    )


def feedback_queries(dataset: QueryDataset) -> QueryDataset:
    result = dataset.model_copy(deep=True)
    known = next(q for q in result.scenarios if q.id == "Q1_1")
    if known.split != "opt":
        swap = next(q for q in result.scenarios if q.theme == known.theme and q.split == "opt")
        swap.split, known.split = known.split, "opt"
    result.previously_exposed = True
    result.source += "；本次已反馈的Q1_1移入opt，保留六类3/1/1平衡；不称为独立未见测试"
    return QueryDataset.model_validate(result.model_dump())


def preview_metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("未执行的评价不能补成0分")
    values = [
        row["exposure"]["score"] / row["exposure"]["n"] if row["exposure"]["n"] else 0
        for row in rows
    ]
    return {
        "mean_preview_score": sum(values) / len(values),
        "mean_formal_formula_score": sum(row["exposure"]["score"] for row in rows) / len(rows),
        "include_rate": sum(row["exposure"]["rank"] is not None for row in rows) / len(rows),
        "mrr": sum(1 / row["exposure"]["rank"] if row["exposure"]["rank"] else 0 for row in rows)
        / len(rows),
        "mean_reason_share": sum(row["reason_share"] for row in rows) / len(rows),
        "query_count": len({row["query_id"] for row in rows}),
        "observations": len(rows),
        "theme_scores": {
            theme: sum(
                value for row, value in zip(rows, values, strict=True) if row["theme"] == theme
            )
            / sum(row["theme"] == theme for row in rows)
            for theme in sorted({row["theme"] for row in rows})
        },
        "theme_formal_scores": {
            theme: sum(row["exposure"]["score"] for row in rows if row["theme"] == theme)
            / sum(row["theme"] == theme for row in rows)
            for theme in sorted({row["theme"] for row in rows})
        },
        "judge_scores": {
            judge: sum(
                value for row, value in zip(rows, values, strict=True) if row["judge"] == judge
            )
            / sum(row["judge"] == judge for row in rows)
            for judge in sorted({row["judge"] for row in rows})
        },
    }


def choose_validation(
    candidates: list[Candidate], scores: dict[str, dict], metric: str = "mean_preview_score"
) -> Candidate:
    return min(
        candidates,
        key=lambda c: (
            -scores[c.id][metric],
            -scores[c.id]["mrr"],
            nonwhite(c.text),
            c.id,
        ),
    )
