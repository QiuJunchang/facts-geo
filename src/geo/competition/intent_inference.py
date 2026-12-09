"""Source-only RAID-style inference; synthetic queries are a separate evaluation input."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import Field

from geo.competition.agents import near_duplicate, prompt
from geo.competition.models import StrictModel
from geo.competition.pipeline import dump, fingerprint


class SourceSummary(StrictModel):
    topic: str
    summary: str
    evidence_fact_ids: list[str] = Field(min_length=1)


class UserRole(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
    who: str
    what: str
    why: str
    how: str
    fact_ids: list[str] = Field(min_length=1)


class SourceIntent(StrictModel):
    primary_intent: str
    refined_intent: str
    roles: list[UserRole] = Field(min_length=3, max_length=6)
    rewrite_steps: list[str] = Field(min_length=3, max_length=8)


class QueryFamily(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
    role_id: str
    theme: str
    kind: Literal["fit", "boundary", "conflict", "unknown"]
    fact_ids: list[str] = Field(min_length=1)
    queries: list[str] = Field(min_length=3, max_length=3)


class StressQuery(StrictModel):
    query: str
    fact_ids: list[str] = Field(min_length=1)


class SyntheticNeeds(StrictModel):
    families: list[QueryFamily] = Field(min_length=10, max_length=10)
    stress: list[StressQuery] = Field(min_length=12, max_length=12)


def bind_fact_ids(ids, product):
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= {f.id for f in product.facts}:
        raise ValueError("意图或需求的事实引用缺失、重复或越界")


def validate_intent(summary, intent, product):
    bind_fact_ids(summary.evidence_fact_ids, product)
    if len({r.id for r in intent.roles}) != len(intent.roles):
        raise ValueError("角色ID重复")
    for role in intent.roles:
        bind_fact_ids(role.fact_ids, product)
    return intent


def split_families(needs, intent, product, seed=42):
    """Keep an entire intent family and its near duplicates in one split."""
    roles = {r.id for r in intent.roles}
    families = needs.families
    if len({f.id for f in families}) != 10:
        raise ValueError("需要10个不同的需求家族")
    if sum(f.kind == "fit" for f in families) < 3:
        raise ValueError("至少需要3个不同的fit适配家族，使opt/val/test都有可比较的适配需求")
    for family in families:
        if family.role_id not in roles:
            raise ValueError("需求引用了未推断的角色")
        bind_fact_ids(family.fact_ids, product)
    for row in needs.stress:
        bind_fact_ids(row.fact_ids, product)
    texts = [q for f in families for q in f.queries] + [s.query for s in needs.stress]
    if len(set("".join(q.split()) for q in texts)) != 42 or any(len(q) < 15 for q in texts):
        raise ValueError("需要42条去重且完整的模拟需求")
    parent = list(range(10))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, left in enumerate(families):
        for j in range(i):
            if any(near_duplicate(a, b) for a in left.queries for b in families[j].queries):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(10):
        groups.setdefault(find(i), []).append(i)
    components = list(groups.values())
    random.Random(seed).shuffle(components)
    remaining = {"opt": 6, "val": 2, "test": 2}
    assignments = {}

    def assign(index):
        if index == len(components):
            return all(v == 0 for v in remaining.values()) and all(
                any(
                    assignments[n] == split and any(families[i].kind == "fit" for i in group)
                    for n, group in enumerate(components)
                )
                for split in remaining
            )
        group = components[index]
        for split in remaining:
            if remaining[split] >= len(group):
                remaining[split] -= len(group)
                assignments[index] = split
                if assign(index + 1):
                    return True
                remaining[split] += len(group)
        return False

    if not assign(0):
        raise ValueError("近义家族无法整组划分18/6/6，需生成更独立的需求家族")
    split_by_index = {i: assignments[n] for n, group in enumerate(components) for i in group}
    rows = [
        {
            "id": f"{family.id}_{j + 1}",
            "theme": family.theme,
            "role_id": family.role_id,
            "group_id": family.id,
            "kind": family.kind,
            "query": query,
            "fact_ids": family.fact_ids,
            "split": split_by_index[i],
        }
        for i, family in enumerate(families)
        for j, query in enumerate(family.queries)
    ]
    rows.extend(
        {
            "id": f"ST{i + 1:02d}",
            "theme": "边界压力",
            "role_id": "",
            "group_id": f"ST{i + 1:02d}",
            "kind": "stress",
            "query": q.query,
            "fact_ids": q.fact_ids,
            "split": "stress",
        }
        for i, q in enumerate(needs.stress)
    )
    return {
        "source": "source-inferred roles and synthetic needs; not official queries",
        "official_queries": False,
        "family_held_out": True,
        "queries": rows,
    }


def infer_and_generate(product, provider, output: Path):
    """Three shared calls. Neither summary nor 4W receives any query or feedback."""
    source = {
        "facts": [f.model_dump() for f in product.facts],
        "original_copy": product.original_copy,
    }
    cache_key = fingerprint(
        {
            "source": source,
            "prompts": {n: prompt(n) for n in ("raid_summary", "raid_roles", "raid_queries")},
        }
    )
    folder = output / "raid"
    key_path = folder / "source_hash.json"
    if key_path.exists() and json.loads(key_path.read_text(encoding="utf-8"))["hash"] != cache_key:
        raise ValueError("RAID缓存与当前事实或Prompt不一致")
    dump(key_path, {"hash": cache_key, "query_or_feedback_in_source_inference": False})

    def call(name, payload, schema):
        path = folder / f"{name}.json"
        if path.exists():
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        result = provider.generate_structured(
            system_prompt=prompt(name),
            user_payload=payload,
            response_model=schema,
            temperature=0.2,
            seed=42,
        )
        dump(path, result)
        return result

    summary = call("raid_summary", source, SourceSummary)
    intent = call("raid_roles", {**source, "summary": summary.model_dump()}, SourceIntent)
    validate_intent(summary, intent, product)
    query_path = folder / "raid_queries.json"
    if query_path.exists():
        needs = SyntheticNeeds.model_validate_json(query_path.read_text(encoding="utf-8"))
        dataset = split_families(needs, intent, product)
    else:
        feedback = ""
        for attempt in range(2):
            needs = provider.generate_structured(
                system_prompt=prompt("raid_queries"),
                user_payload={
                    **source,
                    "summary": summary.model_dump(),
                    "intent": intent.model_dump(),
                    "quality_feedback": feedback,
                },
                response_model=SyntheticNeeds,
                temperature=0.2,
                seed=42 + attempt,
            )
            try:
                dataset = split_families(needs, intent, product)
                break
            except ValueError as exc:
                dump(folder / f"raid_queries_invalid_{attempt}.json", needs)
                feedback = str(exc)
        else:
            raise ValueError("两次模拟需求生成均未通过家族隔离与事实绑定检查")
        dump(query_path, needs)
    dump(folder / "queries.json", dataset)
    return summary, intent, dataset
