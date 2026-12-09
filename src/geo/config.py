from __future__ import annotations

import os
from pathlib import Path

from pydantic import ValidationError

from geo.models import AppConfig
from geo.services.yaml_compat import safe_load

DEFAULT_CONFIG_TEXT = """\
llm:
  provider: fake
  model: ""
  base_url: https://api.openai.com/v1
  api_key_env: GEO_LLM_API_KEY
  temperature: 0.2
  max_retries: 2
  timeout_seconds: 60
  seed: 42
  semantic_verification: false
  max_total_calls: 100
  max_total_tokens: 500000
  max_output_tokens: 4096

pipeline:
  max_candidates: 5
  allow_external_links: false
  min_observations: 2
  split_seed: 42
  max_rounds: 1
  patience: 1
  max_edit_ratio: 1.0
  rule_path: null
  method: query_aware

scoring:
  definition: local_proxy_not_official
  rank_weight: 0.5
  reason_weight: 0.5
  combination: weighted_sum
  reason_mode: grounded
  reason_length_scale: 200
  min_delta: 0.01
  max_group_drop: 0.1

platform:
  adapter: mock
  manual_observations_path: null
  context_path: null

paths:
  run_root: ./runs
  prompt_root: ./prompts
  outputs_root: ./outputs
"""


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> AppConfig:
    defaults = safe_load(DEFAULT_CONFIG_TEXT)
    if path is None:
        return AppConfig.model_validate(defaults)

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")
    raw = safe_load(config_path.read_text(encoding="utf-8")) or {}
    try:
        return AppConfig.model_validate(_deep_merge(defaults, raw))
    except ValidationError as exc:
        raise ValueError(f"invalid config {config_path}: {exc}") from exc


def write_default_config(path: str | Path) -> Path:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing config: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")
    return target


def get_api_key(config: AppConfig) -> str | None:
    return os.getenv(config.llm.api_key_env)
