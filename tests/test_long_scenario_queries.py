"""A different paraphrase of an evaluated intent must not become a new holdout."""

import importlib.util
import json
from pathlib import Path

from geo.competition.models import THEMES


def test_new_holdouts_exclude_entire_previously_evaluated_intent_families(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "long_scenario_runner", Path(__file__).parents[1] / "scripts/run_four_long_scenarios.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, used = [], []
    for n, theme in enumerate(THEMES):
        used_count = 3 if n % 2 == 0 else 2
        for family in range(5):
            gid = f"theme{n}_family{family}"
            for variant in range(3):
                qid = f"{gid}_{variant}"
                rows.append(
                    {"id": qid, "group_id": gid, "theme": theme, "query": qid, "split": "old"}
                )
                if family < used_count and variant == 0:
                    used.append(qid)
    (tmp_path / "queries.json").write_text(json.dumps({"queries": rows}), encoding="utf-8")
    (tmp_path / "evaluation_protocol.json").write_text(
        json.dumps({"dev": used[:3], "val": used[3:9], "test": used[9:]}), encoding="utf-8"
    )
    result = module.unused_queries(tmp_path)["queries"]
    prior_groups = {q["group_id"] for q in rows if q["id"] in used}
    assert {q["group_id"] for q in result}.isdisjoint(prior_groups)
    assert len({q["group_id"] for q in result}) == 15
    assert {
        split: sum(q["split"] == split for q in result) for split in ["dev", "val", "test"]
    } == {"dev": 3, "val": 6, "test": 6}
    for split in ["val", "test"]:
        assert {q["theme"] for q in result if q["split"] == split} == set(THEMES)


def test_balanced_extraction_preserves_overview_all_scenarios_and_complete_sentences():
    spec = importlib.util.spec_from_file_location(
        "long_scenario_runner", Path(__file__).parents[1] / "scripts/run_four_long_scenarios.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    intro = "产品介绍\n" + "这是原始产品概览，所有固定条件随后仍须独立事实审核。" * 8
    faq = "补充FAQ\n问：需要核对吗？\n答：需要自行核对。"
    paragraphs = []
    for numeral in list("一二三四五六七八九") + ["十"]:
        sentences = [
            f"第{numeral}场景的第{n}条完整说明，说明参数与实际整理任务的联系而不添加新功能。"
            for n in range(12)
        ]
        paragraphs.append(
            f"场景{numeral}｜完整任务\n问：怎样安排这项任务？\n答：" + "".join(sentences)
        )
    original = intro + "\n\n" + "\n\n".join(paragraphs) + "\n\n" + faq
    text, audit = module.balance_long_text(original)
    assert audit is not None and len(audit["removed"]) > 0
    assert 3200 <= len("".join(text.split())) <= 3450
    assert text.startswith(intro) and text.endswith(faq)
    assert not module.writing_issues(text)
    for deletion in audit["removed"]:
        assert deletion["complete_sentence"] in original
        assert deletion["complete_sentence"].strip().endswith("。")
