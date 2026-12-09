"""Paper-informed, bounded strategy search. No trained critic or official-score claim."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from geo.competition.models import THEMES, Candidate, CompetitionProduct, ResearchConfig, Scenario
from geo.competition.strategies import RESEARCH_STRATEGIES

INTENT_FACTS = (
    ("F01", "F02", "F06", "F12", "F14"),
    ("F04", "F05", "F13", "F15", "F16"),
    ("F03", "F06", "F13", "F15", "F16"),
    ("F06", "F10", "F11", "F13", "F16"),
    ("F02", "F05", "F06", "F12", "F13", "F14", "F16"),
    ("F07", "F08", "F09", "F16"),
)


def intent_plan(product: CompetitionProduct, queries: list[Scenario]) -> dict:
    if any(q.split != "opt" for q in queries):
        raise ValueError("意图计划只接收opt，禁止val/test进入Editor")
    facts = {f.id: f.text for f in product.facts}
    roles = (
        ("采购与安排人员", "核对费用、总录音量和交付形式", ("F01", "F02", "F06", "F12", "F14")),
        ("录音上传人员", "核对输入语言、文件、联网和事前授权", ("F03", "F07", "F09", "F12", "F14")),
        ("文字校对成员", "回听发言并核对专业词、人物及结论", ("F04", "F05", "F13", "F15", "F16")),
        (
            "团队资料负责人",
            "安排协作、查看和原始音频保存",
            ("F06", "F08", "F09", "F10", "F11", "F16"),
        ),
    )
    return {
        "method": "RAID-inspired deterministic 4W; not a replication of its LLM inference",
        "primary_intent": "判断已录制会议音频能否按给定条件转为供人工核对和交付的文字",
        "roles": [
            {
                "who": who,
                "what": what,
                "why": "单一转写用途未必显式覆盖此角色的选择条件；无需补充时保留原意图。",
                "how": "仅把下列已有事实前提说明清楚，不推断功能或用户必然需求。",
                "evidence": [{"id": fid, "text": facts[fid]} for fid in ids],
            }
            for who, what, ids in roles
        ],
        "needs": [
            {
                "theme": theme,
                "fact_ids": list(ids),
                "opt_queries": [q.query for q in queries if q.theme == theme],
            }
            for theme, ids in zip(THEMES, INTENT_FACTS, strict=True)
        ],
        "terminology": {
            "F06": [
                term
                for suffix, term in (
                    ("DOCX", "Word文档（DOCX）"),
                    ("SRT", "字幕文件（SRT）"),
                    ("TXT", "纯文本（TXT）"),
                )
                if suffix in facts["F06"]
            ],
            "F04": ["说话人区分；不等于真实姓名认证"],
            "F05": ["时间位置、回听定位；不等于内置点击跳转"],
        },
        "constraint": "角色是读者职责，不是产品提供的权限。席位、语言、在线离线条件及导出格式完全以本题事实为准；单席位不能写成多人协作。不能扩充能力或套用其他产品参数；不写入评分、模型或计划说明。",
    }


def text_distance(left: str, right: str) -> float:
    def grams(text):
        text = "".join(text.split())
        return {text[i : i + 4] for i in range(max(1, len(text) - 3))}

    a, b = grams(left), grams(right)
    return 1 - len(a & b) / len(a | b) if a | b else 0


def metric_key(settings: ResearchConfig, *, feedback=False) -> str:
    if settings.selection_metric == "website_preview":
        return "mean_preview_score"
    return "mean_formal_formula_score" if feedback else "mean_exposure"


def measured_best(candidates: list[Candidate], scores: dict, key: str) -> Candidate:
    if not candidates:
        raise ValueError("没有可选文案")
    return min(candidates, key=lambda c: (-scores[c.id][key], len(c.text), c.id))


def strategy_archive(
    candidates: list[Candidate], scores: dict, key: str, settings: ResearchConfig
) -> dict:
    """Archive cells preserve strategy diversity; the value is measured opt exposure."""
    cells = {}
    for candidate in candidates:
        if candidate.strategy in {"original", "previous"}:
            continue
        base = candidate.strategy.split("+")[0]
        spec = RESEARCH_STRATEGIES.get(base, {"format": base, "focus": base, "tone": "neutral"})
        cell = "|".join((spec["format"], spec["focus"], spec["tone"]))
        if cell not in cells or scores[candidate.id][key] > cells[cell]["score"]:
            cells[cell] = {
                "candidate_id": candidate.id,
                "strategy": base,
                "score": scores[candidate.id][key],
                "model": candidate.model,
            }
    by_id = {c.id: c for c in candidates}
    elites = sorted(cells.values(), key=lambda row: (-row["score"], row["candidate_id"]))
    ordered = [by_id[row["candidate_id"]] for row in elites]
    ordered += sorted(
        (c for c in candidates if c.strategy not in {"original", "previous"} and c not in ordered),
        key=lambda c: (-scores[c.id][key], c.id),
    )
    selected = []
    for candidate in ordered:
        if (
            not selected
            or min(text_distance(candidate.text, c.text) for c in selected)
            >= settings.novelty_distance
        ):
            selected.append(candidate)
        if len(selected) == settings.shortlist_size:
            break
    return {
        "kind": "measured_opt_quality_diversity; not a trained critic/MAP-Elites replica",
        "metric": key,
        "source_split": "opt",
        "cells": cells,
        "shortlist": [c.id for c in selected],
        "no_fixed_strategy_bonus": True,
    }


def reflection_plans(
    candidates: list[Candidate],
    scores: dict,
    archive: dict,
    settings: ResearchConfig,
    round_index: int,
) -> list[dict]:
    by_id = {c.id: c for c in candidates}
    plans = []
    for index, cid in enumerate(archive["shortlist"][: settings.refinements_per_round], 1):
        parent = by_id[cid]
        row = scores[cid]
        theme_scores = row.get("theme_scores", row.get("theme_exposure", {}))
        weak = sorted(theme_scores, key=lambda theme: (theme_scores[theme], theme))[:2]
        operation = "answer_first" if index % 2 else "co_locate_conditions"
        plans.append(
            {
                "id": f"R{round_index}_{index:02d}",
                "parent_id": cid,
                "base_strategy": parent.strategy.split("+")[0],
                "operation": operation,
                "weak_themes": weak,
                "source_split": "opt",
                "measured_parent_score": row[archive["metric"]],
                "instruction": (
                    "在较弱需求段先直接回答适配条件，再列事实依据和限制；只改组织次序与表达。"
                    if operation == "answer_first"
                    else "将较弱需求对应的能力与限制放在同一段，删除跨段重复；不删事实，不加功能。"
                ),
            }
        )
    return plans


@dataclass
class SearchResult:
    candidates: list[Candidate]
    scores: dict
    archive: dict


def search_strategies(
    candidates, settings, key, evaluate, refine, save, *, combine=None
) -> SearchResult:
    """Callbacks preserve the caller's pool, judges, caches, budget and checkpoints."""
    scores = evaluate(candidates, 0)
    archive = strategy_archive(candidates, scores, key, settings)
    save("archive_0.json", archive)
    seen = {hashlib.sha256("".join(c.text.split()).encode()).hexdigest() for c in candidates}

    def accept(additions):
        added = []
        for candidate in additions:
            if candidate is None:
                continue
            digest = hashlib.sha256("".join(candidate.text.split()).encode()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                added.append(candidate)
        return added

    evaluation_round = 0
    if combine is not None:
        added = accept(combine(candidates, scores))
        save("synthesis_admission.json", {"accepted_ids": [c.id for c in added]})
        if added:
            candidates = [*candidates, *added]
            evaluation_round += 1
            scores = evaluate(candidates, evaluation_round)
            archive = strategy_archive(candidates, scores, key, settings)
            save(f"archive_{evaluation_round}.json", archive)
    for round_index in range(1, settings.refinement_rounds + 1):
        plans = reflection_plans(candidates, scores, archive, settings, round_index)
        save(f"plans_{round_index}.json", plans)
        added = accept(refine(plans))
        if not added:
            break
        candidates = [*candidates, *added]
        # Re-evaluate the entire changed shared pool, never compare scores from unlike pools.
        evaluation_round += 1
        scores = evaluate(candidates, evaluation_round)
        archive = strategy_archive(candidates, scores, key, settings)
        save(f"archive_{evaluation_round}.json", archive)
    return SearchResult(candidates, scores, archive)
