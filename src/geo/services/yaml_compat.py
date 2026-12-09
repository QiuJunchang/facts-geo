from __future__ import annotations

from typing import Any

try:
    import yaml as _pyyaml
except ModuleNotFoundError:
    _pyyaml = None

from ruamel.yaml import YAML


def safe_load(text: str) -> Any:
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    return YAML(typ="safe").load(text)
