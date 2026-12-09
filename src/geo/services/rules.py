from __future__ import annotations

import json
from pathlib import Path

from geo.models import Intent, PreferenceRule

DEMO_RULES = [
    PreferenceRule(rule_id="direct_answer", instruction="在原始证据范围内前置直接回答需求的事实。"),
    PreferenceRule(
        rule_id="conditions",
        instruction="保留并明确事实的适用条件和限制。",
        applicable_intents=["limitation", "comparison", "recommendation"],
    ),
    PreferenceRule(rule_id="structure", instruction="将原有事实分组，删除重复，不新增事实。"),
]


def load_rules(path: str | None) -> list[PreferenceRule]:
    if path is None:
        return [r.model_copy(deep=True) for r in DEMO_RULES]
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    entries = raw.get("rules", raw.get("filtered_rules")) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("rule file requires a rules or filtered_rules list")
    rules = []
    for index, value in enumerate(entries, 1):
        if isinstance(value, str):
            value = {"rule_id": f"imported_{index}", "instruction": value}
        if not isinstance(value, dict):
            raise ValueError(f"invalid rule at index {index}")
        record = dict(value)
        record.setdefault("source_reference", str(source.resolve()))
        record.setdefault("version", "imported-unversioned")
        unknown = {k: v for k, v in record.items() if k not in PreferenceRule.model_fields}
        record["metadata"] = {**record.get("metadata", {}), **unknown}
        rules.append(PreferenceRule.model_validate(record))
    if len({r.rule_id for r in rules}) != len(rules):
        raise ValueError("rule ids must be unique")
    return rules


def select_rules(rules: list[PreferenceRule], intents: list[Intent]) -> list[PreferenceRule]:
    types = {i.intent_type for i in intents}
    return [
        r
        for r in rules
        if "general" in r.applicable_intents or types.intersection(r.applicable_intents)
    ]
