from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from geo.cli import app
from geo.services.experiments import run_experiment


def test_optimize_and_report_cli_without_key(tmp_path):
    source = tmp_path / "source.md"
    source.write_text("# 测试文档\n\n文档提供已有事实。\n", encoding="utf-8")
    runner = CliRunner()
    run_dir = tmp_path / "run"
    result = runner.invoke(
        app, ["optimize", "--input", str(source), "--output", str(run_dir), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    report = runner.invoke(app, ["report", "--run-dir", str(run_dir)])
    assert report.exit_code == 0, report.output
    assert "null" in report.output
    before = (run_dir / "observations/test.jsonl").read_bytes()
    repeat = runner.invoke(app, ["report", "--run-dir", str(run_dir)])
    assert repeat.exit_code == 0
    assert (run_dir / "observations/test.jsonl").read_bytes() == before
    rerun = runner.invoke(
        app, ["optimize", "--input", str(source), "--output", str(run_dir), "--dry-run"]
    )
    assert rerun.exit_code == 2


def test_four_baseline_experiment_keeps_query_and_context_frozen(
    meeting_product, app_config, tmp_path
):
    result = run_experiment(meeting_product, app_config, tmp_path / "experiment")
    assert [m["method"] for m in result["methods"]] == [
        "original",
        "generic",
        "fixed_rules",
        "query_aware",
    ]
    assert result["same_public_context"]
    assert all(m["is_mock"] and m["joint_delta"] is None for m in result["methods"])
    assert all(Path(m["run_dir"]).joinpath("final_document.md").exists() for m in result["methods"])
