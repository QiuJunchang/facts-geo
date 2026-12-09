from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from geo.models import (
    Candidate,
    CheckResult,
    Decision,
    Portfolio,
    PortfolioEntry,
    Product,
)
from geo.services.storage import RunStorage


class PortfolioError(RuntimeError):
    pass


def _read(path: Path) -> Portfolio:
    return (
        Portfolio.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if path.exists()
        else Portfolio()
    )


def _write(path: Path, portfolio: Portfolio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(portfolio.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def expect_product(path: str | Path, product_id: str) -> Portfolio:
    target = Path(path)
    portfolio = _read(target)
    portfolio.expected_products = list(dict.fromkeys([*portfolio.expected_products, product_id]))
    _write(target, portfolio)
    return portfolio


def add_run(path: str | Path, run_dir: str | Path) -> Portfolio:
    target = Path(path)
    portfolio = _read(target)
    storage = RunStorage.open(run_dir)
    product = storage.read_model("inputs/product.json", Product)
    decision = storage.read_model("final_decision.json", Decision)
    candidates = storage.read_models("checks/passed_candidates.json", Candidate)
    selected = next(
        (item for item in candidates if item.id == decision.candidate_id),
        None,
    )
    if selected is None:
        raise PortfolioError("selected candidate is missing from passed candidates")
    portfolio.entries = [
        item for item in portfolio.entries if item.product_id != product.product_id
    ]
    portfolio.entries.append(
        PortfolioEntry(
            product_id=product.product_id,
            fact_version=product.fact_version,
            run_dir=str(storage.run_dir),
            candidate_id=selected.id,
            text=selected.text,
        )
    )
    portfolio.expected_products = list(
        dict.fromkeys([*portfolio.expected_products, product.product_id])
    )
    portfolio.entries.sort(key=lambda item: item.product_id)
    _write(target, portfolio)
    return portfolio


def audit_submission(path: str | Path) -> list[str]:
    target = Path(path)
    if not target.exists():
        return [f"portfolio file not found: {target}"]
    try:
        portfolio = _read(target)
    except Exception as exc:
        return [f"invalid portfolio: {exc}"]
    entries = {entry.product_id: entry for entry in portfolio.entries}
    issues = [
        f"active product has no final submission: {product_id}"
        for product_id in portfolio.expected_products
        if product_id not in entries
    ]
    for entry in portfolio.entries:
        if entry.product_id not in portfolio.expected_products:
            issues.append(f"portfolio entry is not expected: {entry.product_id}")
        try:
            storage = RunStorage.open(entry.run_dir)
            product = storage.read_model("inputs/product.json", Product)
            decision = storage.read_model("final_decision.json", Decision)
            checks = storage.read_models("checks/results.json", CheckResult)
            candidates = storage.read_models("checks/passed_candidates.json", Candidate)
        except Exception as exc:
            issues.append(f"invalid run artifacts for {entry.product_id}: {exc}")
            continue
        if product.fact_version != entry.fact_version:
            issues.append(f"stale fact version: {entry.product_id}")
        if product.product_id != entry.product_id or decision.product_id != entry.product_id:
            issues.append(f"product identity mismatch: {entry.product_id}")
        if entry.candidate_id != decision.candidate_id:
            issues.append(f"submission is not the final selected candidate: {entry.product_id}")
        if not decision.evaluation_complete:
            issues.append(f"evaluation is incomplete: {entry.product_id}")
        selected = next(
            (item for item in candidates if item.id == entry.candidate_id),
            None,
        )
        if selected is None or selected.text != entry.text:
            issues.append(f"submission copy mismatch: {entry.product_id}")
        selected_check = next(
            (item for item in checks if item.candidate_id == entry.candidate_id),
            None,
        )
        if selected_check is None or not selected_check.passed:
            issues.append(f"selected candidate failed checks: {entry.product_id}")
        if not (Path(entry.run_dir) / "evaluation/test_metrics.json").exists():
            issues.append(f"sealed test evaluation is missing: {entry.product_id}")
    return issues


def build_submission(path: str | Path) -> dict:
    issues = audit_submission(path)
    if issues:
        raise PortfolioError("submission audit failed:\n- " + "\n- ".join(issues))
    portfolio = _read(Path(path))
    return {
        "complete": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "products": {
            entry.product_id: {
                "fact_version": entry.fact_version,
                "candidate_id": entry.candidate_id,
                "copy": entry.text,
            }
            for entry in portfolio.entries
        },
    }
