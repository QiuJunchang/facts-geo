from __future__ import annotations

import json
from pathlib import Path

from geo.models import AppConfig, Product
from geo.pipeline import GEOPipeline
from geo.services.llm import build_llm_provider


def run_experiment(product: Product, config: AppConfig, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"experiment directory already exists: {output}")
    output.mkdir(parents=True)
    llm = build_llm_provider(config)
    rows, query_hashes, context_hashes = [], set(), set()
    for method in ("original", "generic", "fixed_rules", "query_aware"):
        variant = config.model_copy(deep=True)
        variant.pipeline.method = method
        storage, _ = GEOPipeline(config=variant, llm=llm).run(product, output=output / method)
        report = storage.read_json("report.json")
        query_hashes.add(storage.hash_value(storage.read_json("inputs/query_snapshot.json")))
        context_hashes.add(report["fingerprints"]["context_sha256"])
        rows.append(
            {
                "method": method,
                "selected": report["selected"],
                "joint_score": report["joint_score"],
                "joint_delta": report["joint_delta"],
                "is_mock": report["is_mock"],
                "scoring_eligible": report["scoring_eligible"],
                "run_dir": str(storage.run_dir),
            }
        )
    if len(query_hashes) != 1 or len(context_hashes) != 1:
        raise ValueError("experiment queries or public context changed between methods")
    result = {
        "proxy_only": True,
        "competition_score": None,
        "methods": rows,
        "query_sha256": next(iter(query_hashes)),
        "same_public_context": True,
        "budget_scope": "shared_across_methods",
        "usage": getattr(llm, "usage", {"is_mock": True}),
    }
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
