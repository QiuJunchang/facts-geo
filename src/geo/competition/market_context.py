"""Validate a source-independent query panel and separately audited product seeds."""

import json
from pathlib import Path

from geo.competition.crowded import load_seeds
from geo.competition.models import CompetitionProduct


def load_market(path: Path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    dataset = spec["dataset"]
    rows = dataset["queries"]
    if dataset.get("official_queries") is not False:
        raise ValueError("共同需求必须明确标为非官方模拟查询")
    if len({q["id"] for q in rows}) != len(rows) or len(
        {"".join(q["query"].split()) for q in rows}
    ) != len(rows):
        raise ValueError("共同需求ID或正文重复")
    if any(len(q["query"]) < 15 for q in rows):
        raise ValueError("共同需求不能为空或过短")
    for split, count in [("opt", 18), ("val", 6), ("test", 6), ("stress", 12)]:
        if sum(q["split"] == split for q in rows) != count:
            raise ValueError("共同需求需18/6/6整组留出及12条压力题")
    groups = {}
    for q in rows:
        groups.setdefault(q["group_id"], set()).add(q["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("同一需求家族不能跨分区")
    seeds, companions = [], []
    for source in spec["background_products"]:
        product_path = (path.parent / source["product"]).resolve()
        product = CompetitionProduct.model_validate_json(product_path.read_text(encoding="utf-8"))
        manifest = (path.parent / source["seeds"]).resolve()
        audited = {s["id"]: s for s in load_seeds(manifest, product)}
        for sid in source["background_ids"]:
            seeds.append(audited[sid])
        for sid in source.get("owned_ids", []):
            seed = audited[sid]
            companions.append({"product_id": f"own_{sid}", "text": seed["text"]})
    if len({d["product_id"] for d in companions}) != len(companions):
        raise ValueError("固定本队文案ID重复")
    provenance = {
        "spec": spec,
        "audited_backgrounds": [
            {k: s[k] for k in ["id", "sha256", "check_sha256", "facts_hash"]} for s in seeds
        ],
        "owned_documents": companions,
    }
    return dataset, seeds, companions, provenance
