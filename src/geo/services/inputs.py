from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from geo.models import Portfolio, Product
from geo.services.yaml_compat import safe_load


def load_product(path: str | Path) -> Product:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"product file not found: {source}")
    if source.suffix.lower() in {".yaml", ".yml"}:
        raw = safe_load(source.read_text(encoding="utf-8"))
    elif source.suffix.lower() == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
    else:
        raise ValueError("product file must be .yaml, .yml or .json")
    if not isinstance(raw, dict):
        raise ValueError("product file must contain an object")
    try:
        return Product.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid product file {source}: {exc}") from exc


def load_portfolio(path: str | Path) -> Portfolio:
    source = Path(path)
    if not source.exists():
        return Portfolio()
    raw = json.loads(source.read_text(encoding="utf-8"))
    return Portfolio.model_validate(raw)
