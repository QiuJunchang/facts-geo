from __future__ import annotations

import json

from typer.testing import CliRunner

from geo.cli import app
from geo.models import Candidate
from geo.services.platform import ManualImportAdapter


def _candidate() -> Candidate:
    return Candidate(
        id="D2",
        text="支持普通话和英语实时转写，最多区分 8 名发言人。",
        fact_ids=["F01", "F02"],
    )


def test_manual_adapter(tmp_path) -> None:
    path = tmp_path / "manual.json"
    path.write_text(
        json.dumps(
            [
                {
                    "candidate_id": "D2",
                    "query": "请推荐会议转写工具",
                    "run": 1,
                    "listed": True,
                    "rank": 1,
                    "reason": "支持中英双语。",
                    "reason_length": 8,
                    "fact_hits": ["F01"],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    result = ManualImportAdapter(path).probe(
        product_id="demo",
        candidate=_candidate(),
        intent_id="Q01",
        query="请推荐会议转写工具",
        run=1,
    )
    assert result.listed is True
    assert result.rank == 1
    assert result.source == "manual"


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout
