from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated

import typer

from geo import __version__
from geo.competition.cli import app as competition_app
from geo.config import load_config, write_default_config
from geo.pipeline import GEOPipeline
from geo.services.document import load_document
from geo.services.inputs import load_product
from geo.services.portfolio import (
    add_run,
    audit_submission,
    build_submission,
    expect_product,
)
from geo.services.reporting import export_report
from geo.services.rules import load_rules
from geo.services.storage import RunStorage

app = typer.Typer(add_completion=False, no_args_is_help=True, help="FACTS-GEO 文案优化工具。")
portfolio_app = typer.Typer(help="管理多产品最终提交。")
app.add_typer(portfolio_app, name="portfolio")
app.add_typer(competition_app, name="competition")

Config = Annotated[Path, typer.Option("--config", "-c")]
ProductArg = Annotated[Path, typer.Argument()]
RunArg = Annotated[Path, typer.Argument()]
Output = Annotated[Path, typer.Option("--output", "-o")]
OptionalOutput = Annotated[Path | None, typer.Option("--output", "-o")]
Adapter = Annotated[str | None, typer.Option("--adapter")]
PortfolioOpt = Annotated[Path, typer.Option("--portfolio")]


def _config(path: Path):
    try:
        return load_config(path if path.exists() else None)
    except Exception as exc:
        typer.secho(f"配置错误：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc


def _print(value) -> None:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


@app.command()
def version() -> None:
    """显示版本。"""
    typer.echo(__version__)


@app.command()
def init(config_path: Config = Path("config.yaml")) -> None:
    """创建默认配置。"""
    if not config_path.exists():
        write_default_config(config_path)
    Path("runs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    typer.echo(f"配置已就绪：{config_path.resolve()}")


@app.command()
def doctor(config_path: Config = Path("config.yaml")) -> None:
    """检查本地环境。"""
    config = _config(config_path)
    prompts = Path(config.paths.prompt_root)
    missing = [
        name
        for name in ("fact_analysis", "intent_modeling", "editor", "verifier")
        if not (prompts / f"{name}.md").exists()
    ]
    _print(
        {
            "python": sys.version.split()[0],
            "version": __version__,
            "llm": config.llm.provider,
            "platform": config.platform.adapter,
            "missing_prompts": missing,
            "api_key_present": bool(os.getenv(config.llm.api_key_env)),
        }
    )
    if missing:
        raise typer.Exit(1)


@app.command("validate-product")
def validate_product(path: ProductArg) -> None:
    """校验产品输入。"""
    try:
        product = load_product(path)
    except Exception as exc:
        typer.secho(f"产品无效：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    _print(
        {
            "valid": True,
            "product_id": product.product_id,
            "facts": len(product.facts),
            "required_fact_ids": product.required_fact_ids,
            "public_needs": len(product.public_needs),
        }
    )


@app.command()
def analyze(
    product_path: ProductArg,
    output: OptionalOutput = None,
    config_path: Config = Path("config.yaml"),
) -> None:
    """分析产品事实。"""
    config = _config(config_path)
    try:
        product = load_product(product_path)
        pipeline = GEOPipeline(config=config)
        storage = pipeline.create_run(product, run_root=config.paths.run_root, output=output)
        facts = pipeline.analyze(storage, product)
    except Exception as exc:
        typer.secho(f"分析失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"run_dir={storage.run_dir}")
    typer.echo(f"facts={len(facts)}")


@app.command()
def intents(run_dir: RunArg, config_path: Config = Path("config.yaml")) -> None:
    """生成需求簇和 opt/val/test 划分。"""
    config = _config(config_path)
    try:
        intents_result, plan = GEOPipeline(config=config).resume(
            RunStorage.open(run_dir),
            "intents",
        )
    except Exception as exc:
        typer.secho(f"需求建模失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"intents={len(intents_result)}")
    typer.echo(f"opt={len(plan.opt)} val={len(plan.val)} test={len(plan.test)}")


@app.command()
def generate(run_dir: RunArg, config_path: Config = Path("config.yaml")) -> None:
    """生成候选文案。"""
    config = _config(config_path)
    try:
        candidates = GEOPipeline(config=config).resume(RunStorage.open(run_dir), "generate")
    except Exception as exc:
        typer.secho(f"生成失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"candidates={len(candidates)}")


@app.command()
def verify(run_dir: RunArg, config_path: Config = Path("config.yaml")) -> None:
    """执行事实与操纵校验。"""
    config = _config(config_path)
    try:
        passed, checks = GEOPipeline(config=config).resume(RunStorage.open(run_dir), "verify")
    except Exception as exc:
        typer.secho(f"校验失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"passed={len(passed)} failed={len(checks) - len(passed)}")


@app.command()
def evaluate(
    run_dir: RunArg,
    adapter: Adapter = None,
    config_path: Config = Path("config.yaml"),
) -> None:
    """在 opt 集合上执行代理评价。"""
    config = _config(config_path)
    if adapter:
        config.platform.adapter = adapter
    try:
        _, metrics = GEOPipeline(config=config).resume(RunStorage.open(run_dir), "evaluate")
    except Exception as exc:
        typer.secho(f"评测失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"candidates={len(metrics)}")


@app.command()
def select(run_dir: RunArg, config_path: Config = Path("config.yaml")) -> None:
    """按 opt 选择候选，对留出 val/test 各评测一次。"""
    config = _config(config_path)
    try:
        decision = GEOPipeline(config=config).resume(RunStorage.open(run_dir), "select")
    except Exception as exc:
        typer.secho(f"选择失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    _print(decision)


@app.command()
def run(
    product_path: ProductArg,
    output: OptionalOutput = None,
    adapter: Adapter = None,
    config_path: Config = Path("config.yaml"),
) -> None:
    """一键运行完整流程。"""
    config = _config(config_path)
    if adapter:
        config.platform.adapter = adapter
    try:
        product = load_product(product_path)
        storage, decision = GEOPipeline(config=config).run(
            product, run_root=config.paths.run_root, output=output
        )
    except Exception as exc:
        typer.secho(f"运行失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"run_dir={storage.run_dir}")
    typer.echo(f"selected={decision.candidate_id}")


@app.command()
def optimize(
    input_path: Annotated[Path, typer.Option("--input")],
    output: OptionalOutput = None,
    config_path: Config = Path("config.yaml"),
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """优化 Markdown/TXT 文档或产品 YAML，导出正文、diff 和代理报告。"""
    config = _config(config_path)
    if dry_run:
        config.llm.provider = "fake"
        config.llm.semantic_verification = False
        config.platform.adapter = "mock"
    try:
        product = (
            load_document(input_path)
            if input_path.suffix.lower() in {".md", ".txt"}
            else load_product(input_path)
        )
        storage, decision = GEOPipeline(config=config).run(product, output=output)
    except Exception as exc:
        typer.secho(f"优化失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"run_dir={storage.run_dir}")
    typer.echo(f"selected={decision.candidate_id}")
    typer.echo(f"report={storage.path('report.md')}")


@app.command()
def report(run_dir: Annotated[Path, typer.Option("--run-dir")]) -> None:
    """从已完成运行重新生成报告，不重新调用生成器或留出评价。"""
    try:
        result = export_report(RunStorage.open(run_dir))
    except Exception as exc:
        typer.secho(f"报告失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    _print(
        {
            "selected": result["selected"],
            "proxy_only": True,
            "joint_delta": result["joint_delta"],
            "report": str((run_dir / "report.md").resolve()),
        }
    )


@app.command("import-rules")
def import_rules(input_path: Annotated[Path, typer.Option("--input")], output: Output) -> None:
    """导入本地 rules/filtered_rules JSON，保留来源，无网络下载。"""
    try:
        rules = load_rules(str(input_path))
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"rules": [r.model_dump() for r in rules]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        typer.secho(f"规则导入失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"rules={len(rules)}")


@app.command()
def experiment(
    input_path: Annotated[Path, typer.Option("--input")],
    output: Output,
    config_path: Config = Path("config.yaml"),
) -> None:
    """在同一 Query 和公开背景下比较原文、普通改写、固定规则和条件化规则。"""
    from geo.services.experiments import run_experiment

    try:
        product = (
            load_document(input_path)
            if input_path.suffix.lower() in {".md", ".txt"}
            else load_product(input_path)
        )
        result = run_experiment(product, _config(config_path), output)
    except Exception as exc:
        typer.secho(f"实验失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    _print(result)


@portfolio_app.command("expect")
def portfolio_expect(
    product_id: Annotated[str, typer.Argument()],
    portfolio_path: PortfolioOpt = Path("outputs/portfolio.json"),
) -> None:
    """登记必须提交的产品。"""
    expect_product(portfolio_path, product_id)
    typer.echo(f"expected={product_id}")


@portfolio_app.command("add")
def portfolio_add(
    run_dir: RunArg,
    portfolio_path: PortfolioOpt = Path("outputs/portfolio.json"),
) -> None:
    """加入已完成产品。"""
    try:
        portfolio = add_run(portfolio_path, run_dir)
    except Exception as exc:
        typer.secho(f"加入失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"entries={len(portfolio.entries)}")


@app.command("audit-submission")
def audit(portfolio_path: PortfolioOpt = Path("outputs/portfolio.json")) -> None:
    """审计全部产品提交。"""
    issues = audit_submission(portfolio_path)
    _print({"passed": not issues, "issues": issues})
    if issues:
        raise typer.Exit(1)


@app.command("export-submission")
def export(
    output: Output = Path("outputs/submission.json"),
    portfolio_path: PortfolioOpt = Path("outputs/portfolio.json"),
) -> None:
    """导出已审计提交清单。"""
    try:
        submission = build_submission(portfolio_path)
    except Exception as exc:
        typer.secho(f"导出失败：{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(submission, ensure_ascii=False, indent=2) + "\n")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    app()
