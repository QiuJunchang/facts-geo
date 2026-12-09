from __future__ import annotations

import difflib

from geo.models import Candidate, Decision, Product
from geo.services.storage import RunStorage


def export_report(storage: RunStorage) -> dict:
    product = storage.read_model("inputs/product.json", Product)
    decision = storage.read_model("final_decision.json", Decision)
    candidates = storage.read_models("checks/passed_candidates.json", Candidate)
    selected = next(c for c in candidates if c.id == decision.candidate_id)
    opt = decision.metrics["optimization"]
    current = opt[selected.id]
    report = {
        "product_id": product.product_id,
        "selected": selected.id,
        "selection_reason": decision.reason,
        "score_definition": storage.read_json("inputs/config.json")["scoring"],
        "proxy_only": True,
        "competition_score": None,
        "effect_validated": False,
        "is_mock": current["is_mock"],
        "scoring_eligible": current["scoring_eligible"],
        "joint_score": current["joint_score"],
        "baseline_joint_score": opt.get("D0", {}).get("joint_score"),
        "selection_split": "opt",
        "heldout_used_for_selection": False,
        "metrics": decision.metrics,
        "fingerprints": storage.read_json("inputs/fingerprints.json"),
    }
    report["usage"] = (
        storage.read_json("evaluation/usage.json")
        if storage.path("evaluation/usage.json").exists()
        else {}
    )
    report["checks"] = storage.read_json("checks/results.json")
    base = report["baseline_joint_score"]
    report["joint_delta"] = (
        current["joint_score"] - base
        if (current["scoring_eligible"] and base is not None)
        else None
    )
    storage.path("final_document.md").write_text(selected.text, encoding="utf-8")
    diff = "".join(
        difflib.unified_diff(
            product.original_copy.splitlines(keepends=True),
            selected.text.splitlines(keepends=True),
            fromfile="original",
            tofile="final",
        )
    )
    storage.path("changes.diff").write_text(diff, encoding="utf-8")
    storage.write_json("report.json", report, overwrite=True)
    text = (
        f"# GEO 运行报告\n\n产品：{product.product_id}\n\n选择：{selected.id}\n\n"
        f"理由：{decision.reason}\n\n本次指标均为本地代理结果；比赛评分不可观测。\n\n"
        f"Mock：{current['is_mock']}；可用于候选比较：{current['scoring_eligible']}\n\n"
        f"联合分：{current['joint_score']}；MRR：{current['mrr']}；理由分：{current['reason_score']}\n\n"
        f"相对原文联合增益：{report['joint_delta']}\n\n"
        "联合公式与权重保存在 report.json 的 score_definition。默认权重是工程初值，非官方公式。\n\n"
        "选择仅使用 Q_opt；Q_val 与 Q_test 对最终版本各评测一次，不参与回选。\n"
    )
    storage.path("report.md").write_text(text, encoding="utf-8")
    return report
