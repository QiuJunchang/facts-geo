from __future__ import annotations

from pathlib import Path


class PromptLibrary:
    """Loads prompt templates from disk so they remain reviewable."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._cache: dict[str, str] = {}

    def load(self, name: str) -> str:
        if name in self._cache:
            return self._cache[name]
        path = self.root / f"{name}.md"
        if not path.exists():
            raise FileNotFoundError(f"prompt not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"prompt is empty: {path}")
        self._cache[name] = text
        return text
