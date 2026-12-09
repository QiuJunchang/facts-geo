"""Reuse paid drafts after a reviewer outage; never reuse verdicts or scores."""

import json
from pathlib import Path

from geo.competition.models import Candidate
from geo.competition.validation import hard_issues


def validate_source(previous: dict, current: dict):
    for key in (
        "task_sources",
        "queries",
        "pool",
        "prompts",
        "research_code",
        "feedback_diagnosis",
    ):
        if previous.get(key) != current.get(key):
            raise ValueError(f"草稿复用的{key}不同，不能复用")
    left, right = previous["config"], current["config"]
    # Reviewers/judges may change. All writer routes, inherited wire settings,
    # strategies, seeds and content plans must remain the same.
    for key in set(left) | set(right):
        if key not in {"llm", "judges"} and left.get(key) != right.get(key):
            raise ValueError(f"草稿复用的生成配置{key}不同")
    if {k: v for k, v in left["llm"].items() if k != "model"} != {
        k: v for k, v in right["llm"].items() if k != "model"
    }:
        raise ValueError("草稿复用的生成器继承设置不同")


def load_drafts(source: Path, label: str, product, config):
    drafts = {}
    routes = {route.name: route for route in config.generators}
    for path in sorted((source / f"independent_{label}/attempts").glob("N*_*.json")):
        if path.stem.endswith("_check"):
            continue
        candidate = Candidate.model_validate_json(path.read_text(encoding="utf-8"))
        route = routes.get(candidate.generator)
        if route is None or candidate.model != route.model:
            raise ValueError("复用稿件的实际生成路由不匹配")
        if candidate.strategy not in config.strategies or candidate.id in drafts:
            continue
        if not hard_issues(candidate.text, product):
            drafts[candidate.id] = (candidate, path)
    return drafts


def failed_writer(source: Path, label: str, cid: str):
    path = source / f"independent_{label}/errors/{cid}_0.json"
    if path.exists():
        error = json.loads(path.read_text(encoding="utf-8"))
        if error.get("cause") in {"ReadTimeout", "ConnectTimeout"}:
            return error
    return None
