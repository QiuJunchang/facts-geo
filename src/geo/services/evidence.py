"""Conservative evidence matching shared by validation and reason scoring.

Exact normalized clause support is intentional. Paraphrases need semantic review;
character overlap alone must never authorize new factual claims.
"""

from __future__ import annotations

import re
import unicodedata

NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?")
CLAUSES = re.compile(r"[。！？!?；;，,\n]+")
PREFIX = re.compile(r"^(?:核心能力|使用条件与限制|功能|限制|适用条件)[：:]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s\W_]+", "", text)


def tokens(text: str) -> set[str]:
    text = normalize(text)
    words = set(re.findall(r"[a-z0-9]+", text))
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    words.update(chinese[i : i + 2] for i in range(len(chinese) - 1))
    return words


def clauses(text: str) -> list[str]:
    return [PREFIX.sub("", s.strip()) for s in CLAUSES.split(text) if s.strip()]


def supported(claim: str, sources: list[str]) -> bool:
    value = normalize(claim)
    return bool(value) and any(
        value == normalize(part) for source in sources for part in clauses(source)
    )


def unsupported_clauses(
    text: str, sources: list[str], *, product_name: str = "", category: str = ""
) -> list[str]:
    sources = [*sources]
    if product_name and category:
        sources.extend([f"{product_name}是{category}", f"{product_name}是一款{category}"])
    return [claim for claim in clauses(text) if not supported(claim, sources)]


def numeric_conflicts(text: str, sources: list[str]) -> list[str]:
    """Detect altered values in otherwise matching evidence clauses, not a global number set."""
    conflicts = []
    for claim in clauses(text):
        values = NUMBER.findall(claim)
        if not values:
            continue
        skeleton = normalize(NUMBER.sub("NUMBER", claim))
        matched = [
            s
            for source in sources
            for s in clauses(source)
            if normalize(NUMBER.sub("NUMBER", s)) == skeleton
        ]
        if matched and not any(NUMBER.findall(s) == values for s in matched):
            conflicts.append(claim)
    return conflicts
