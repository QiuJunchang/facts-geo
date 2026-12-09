from __future__ import annotations

import hashlib
from pathlib import Path

from geo.models import Fact, Product


def load_document(path: str | Path, max_chars: int = 250000) -> Product:
    source = Path(path)
    if source.suffix.lower() not in {".md", ".txt"}:
        raise ValueError("document input must be Markdown or TXT")
    if source.stat().st_size > max_chars * 4:
        raise ValueError("document is too large")
    try:
        text = source.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("document must use UTF-8 encoding") from exc
    if not text.strip() or len(text) > max_chars:
        raise ValueError("document must be nonempty and at most 250000 characters")
    title = next(line.lstrip("# ").strip() for line in text.splitlines() if line.strip())
    facts = [
        Fact(id=f"F{i:04}", text=line.strip(), source_span=line.strip(), kind="document")
        for i, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Product(
        product_id=f"doc_{digest[:12]}",
        name=title,
        fact_version=digest,
        facts_text=text,
        original_copy=text,
        facts=facts,
        required_fact_ids=[f.id for f in facts],
        max_chars=max(100, len(text) * 2),
        document_mode=True,
        source_path=str(source.resolve()),
    )
