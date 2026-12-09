"""GEO-2 editorial planning and synthesis, inside current audit/budget boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import Field

from geo.competition.agents import prompt
from geo.competition.models import Candidate, Draft, StrictModel
from geo.services.llm import BudgetExceeded, LLMError


class EditorialAngle(StrictModel):
    strategy: str
    main_angle: str = Field(min_length=5)
    reader_need: str = Field(min_length=5)
    opening_fact_ids: list[str] = Field(min_length=2, max_length=6)
    ordered_fact_ids: list[str] = Field(min_length=16, max_length=16)
    organization: str = Field(min_length=5)


class EditorialPlan(StrictModel):
    angles: list[EditorialAngle] = Field(min_length=1, max_length=6)


def digest(text):
    return hashlib.sha256("".join(text.split()).encode("utf-8")).hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_plan(plan, product, strategies):
    expected = {f.id for f in product.facts}
    if len(plan.angles) != len(strategies) or {a.strategy for a in plan.angles} != set(strategies):
        raise ValueError("编辑计划必须逐一覆盖配置的写作策略")
    if len({a.main_angle.strip() for a in plan.angles}) != len(plan.angles):
        raise ValueError("编辑计划的主角度不能重复")
    for angle in plan.angles:
        if set(angle.ordered_fact_ids) != expected:
            raise ValueError("每个角度的事实顺序必须完整覆盖本题16项事实")
        if not set(angle.opening_fact_ids) <= expected or len(set(angle.opening_fact_ids)) < 2:
            raise ValueError("开篇依据必须绑定本题至少两项不同事实")
    return plan


def prepare_editorial_plan(product, config, provider, output):
    """One shared source-only planning call; never accepts any query or evaluation rows."""
    path = output / "research/editorial_plan.json"
    payload = {
        "facts": [f.model_dump() for f in product.facts],
        "original_copy": product.original_copy,
        "strategies": config.strategies,
    }
    source_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["source_hash"] != source_hash:
            raise ValueError("编辑计划与本题事实或策略快照不一致")
        return validate_plan(
            EditorialPlan.model_validate(record["plan"]), product, config.strategies
        )
    plan = provider.generate_structured(
        system_prompt=prompt("editor_plan"),
        user_payload=payload,
        response_model=EditorialPlan,
        temperature=0.3,
        seed=config.split_seed,
    )
    validate_plan(plan, product, config.strategies)
    save(
        path,
        {"source": "product_facts_only", "source_hash": source_hash, "plan": plan.model_dump()},
    )
    return plan


def angle_payload(plan, strategy):
    if plan is None:
        return {}
    angle = next((a for a in plan.angles if a.strategy == strategy), None)
    return {"editorial_angle": angle.model_dump()} if angle else {}


def synthesis_parents(candidates, scores, key, limit):
    """Keep the best opt draft, then prefer other formats/families among audited drafts."""
    ranked = sorted(
        (c for c in candidates if c.strategy not in {"original", "previous"}),
        key=lambda c: (-scores[c.id][key], c.id),
    )
    unique = []
    seen = set()
    for candidate in ranked:
        if digest(candidate.text) not in seen:
            unique.append(candidate)
            seen.add(digest(candidate.text))
    selected = []
    while unique and len(selected) < limit:
        choice = (
            unique[0]
            if not selected
            else min(
                unique,
                key=lambda c: (
                    c.strategy.split("+")[0] in {p.strategy.split("+")[0] for p in selected},
                    c.family in {p.family for p in selected},
                    -scores[c.id][key],
                    c.id,
                ),
            )
        )
        selected.append(choice)
        unique.remove(choice)
    return selected


def synthesize_candidate(*, parents, context, product, config, router, verifier, output):
    """A normal audited candidate, not a final selection. Resume only within frozen inputs."""
    lineage_path = output / "research/synthesis.json"
    lineage = {
        "source_split": "opt",
        "parents": [{"id": p.id, "text_hash": digest(p.text)} for p in parents],
        "automatic_winner": False,
    }
    if lineage_path.exists():
        previous = json.loads(lineage_path.read_text(encoding="utf-8"))
        if previous["parents"] != lineage["parents"]:
            raise ValueError("综合稿的来源草稿与已保存快照不一致")
    if len(parents) < 2:
        save(lineage_path, {**lineage, "status": "skipped_insufficient_distinct_parents"})
        return None
    route = next(
        (r for r in config.generators if r.name == config.editorial.synthesis_generator), None
    )
    cid = "C_COMBINED"
    writer = router.get(route)
    feedback = None
    for attempt in range(config.repair_attempts + 1):
        draft_path = output / f"attempts/{cid}_{attempt}.json"
        check_path = output / f"attempts/{cid}_{attempt}_check.json"
        error_path = output / f"errors/{cid}_{attempt}.json"
        if error_path.exists():
            save(lineage_path, {**lineage, "status": "request_unavailable"})
            return None
        try:
            if draft_path.exists():
                candidate = Candidate.model_validate_json(draft_path.read_text(encoding="utf-8"))
            else:
                draft = writer.generate_structured(
                    system_prompt=prompt("editor_synthesis"),
                    user_payload={
                        **context,
                        "strategy": "synthesis",
                        "source_drafts": [{"id": p.id, "text": p.text} for p in parents],
                        "repair": feedback,
                    },
                    response_model=Draft,
                    temperature=route.temperature if route else 0.5,
                    seed=config.split_seed + 1000 + attempt,
                )
                candidate = Candidate(
                    id=cid,
                    text=draft.text,
                    strategy="synthesis",
                    generator=route.name if route else "default",
                    family=route.family if route else "",
                    model=router.resolved_models.get(route.name, "mock")
                    if route
                    else config.llm.model,
                )
                save(draft_path, candidate.model_dump())
            check = (
                json.loads(check_path.read_text(encoding="utf-8"))
                if check_path.exists()
                else verifier.verify(product, candidate.text)
            )
            save(check_path, check)
            save(output / f"checks/{cid}.json", check)
            if check["passed"]:
                save(output / f"candidates/{cid}.json", candidate.model_dump())
                save(lineage_path, {**lineage, "status": "audited", "candidate_id": cid})
                return candidate
            if check.get("review_unavailable"):
                save(lineage_path, {**lineage, "status": "review_unavailable"})
                return None
            feedback = {"previous_text": candidate.text, "check": check}
        except BudgetExceeded:
            raise
        except LLMError as exc:
            save(error_path, {"error": type(exc).__name__})
            save(lineage_path, {**lineage, "status": "request_unavailable"})
            return None
    save(lineage_path, {**lineage, "status": "rejected"})
    return None
