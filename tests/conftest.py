from __future__ import annotations

from pathlib import Path

import pytest

from geo.config import load_config
from geo.models import Product
from geo.services.inputs import load_product

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def meeting_product() -> Product:
    return load_product(ROOT / "examples/meeting_notes_x.yaml")


@pytest.fixture
def audio_product() -> Product:
    return load_product(ROOT / "examples/audio_notes_z.yaml")


@pytest.fixture
def app_config(tmp_path: Path):
    config = load_config(ROOT / "config.yaml")
    config.paths.run_root = str(tmp_path / "runs")
    config.paths.outputs_root = str(tmp_path / "outputs")
    config.paths.prompt_root = str(ROOT / "prompts")
    config.pipeline.min_observations = 1
    return config
