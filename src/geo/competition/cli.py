from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import httpx
import typer

from geo.competition.demo import DemoProvider
from geo.competition.models import (
    CompetitionConfig,
    CompetitionProduct,
    PublicPool,
    QueryDataset,
    Ranking,
)
from geo.competition.pipeline import CompetitionPipeline, dump
from geo.competition.scoring import aggregate_online, combined_score
from geo.competition.validation import audit_zip, package_answer
from geo.models import AppConfig
from geo.services.llm import build_llm_provider
from geo.services.yaml_compat import safe_load

app = typer.Typer(
    no_args_is_help=True, help="正式赛规多Agent框架：事实加载、场景写作、曝光评测、ZIP打包。"
)
OptPath = Annotated[Path, typer.Option()]


def read(path: Path):
    return safe_load(path.read_text(encoding="utf-8"))


def show(obj):
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2))


@app.command("prepare")
def prepare(
    input_path: Annotated[Path, typer.Option("--input")],
    product_id: Annotated[str, typer.Option("--product-id")],
    source: Annotated[str, typer.Option()],
    output: OptPath,
):
    """显式映射已有结构化产品为新输入；不猜测正式产品编号。"""
    if output.exists():
        raise typer.BadParameter("输出已存在")
    old = read(input_path)
    product = CompetitionProduct(
        product_id=product_id,
        name=old["name"],
        original_copy=old["original_copy"],
        facts=[{"id": f["id"], "text": f["text"]} for f in old["facts"]],
        source=source,
    )
    dump(output, product)
    show({"output": str(output.resolve()), "facts": len(product.facts)})


@app.command("plan")
def plan(config: OptPath, generated_queries: bool = False):
    """只估算调用上界，不访问模型。实际预算仍由共享LLM适配器硬限制。"""
    settings = CompetitionConfig.model_validate(read(config))
    writers = len(settings.strategies) * max(1, len(settings.generators))
    attempts = writers * (1 + settings.repair_attempts)
    judges = max(1, len(settings.judges))
    opt_calls = 18 if settings.selection_mode == "shared_pool" else 18 * (1 + writers)
    logical_max = (
        4 * (1 + attempts)
        + attempts
        + (opt_calls + 24) * settings.repetitions * judges * (1 + settings.ranking_retries)
        + 2 * int(generated_queries)
    )
    refinements = 0
    synthesis_attempts = 0
    planning_calls = int(settings.editorial.enabled)
    if settings.research.enabled:
        refinements = settings.research.refinement_rounds * settings.research.refinements_per_round
        synthesis_count = int(settings.editorial.enabled and settings.editorial.synthesis)
        synthesis_attempts = synthesis_count * (1 + settings.repair_attempts)
        final_count = writers + refinements + synthesis_count
        rounds = settings.research.refinement_rounds + 1 + synthesis_count
        per_round = 18 if settings.selection_mode == "shared_pool" else 18 * (1 + final_count)
        validation = 6 * (1 + min(final_count, settings.research.shortlist_size))
        test = 12
        # Initial drafts may repair; each refinement has one draft and bounded verification.
        logical_max = (
            4 * (1 + attempts + refinements + synthesis_attempts)
            + attempts
            + refinements
            + synthesis_attempts
            + planning_calls
            + (per_round * rounds + validation + test)
            * settings.repetitions
            * judges
            * (1 + settings.ranking_retries)
            + 2 * int(generated_queries)
        )
    show(
        {
            "logical_call_upper_bound": logical_max,
            "requested_candidates": writers,
            "maximum_refinements": refinements,
            "editorial_planning_calls": planning_calls,
            "maximum_synthesis_attempts": synthesis_attempts,
            "selection_split": "val" if settings.research.enabled else "opt",
            "judge_count": judges,
            "selection_mode": settings.selection_mode,
            "network_attempt_upper_bound": logical_max * (1 + settings.llm.max_retries),
            "configured_call_cap": settings.llm.max_total_calls,
            "configured_reserved_token_cap": settings.llm.max_total_tokens,
            "note": "不是费用报价；达到预算会终止并保留中间结果。可减少strategies或repetitions控制成本。",
        }
    )


@app.command("list-models")
def list_models(config: OptPath):
    """只读取中转站/models，不发起生成请求；不输出凭据。"""
    settings = CompetitionConfig.model_validate(read(config))
    key = os.environ.get(settings.llm.api_key_env)
    if not key:
        raise typer.BadParameter(f"缺少环境变量 {settings.llm.api_key_env}")
    with httpx.Client(timeout=settings.llm.timeout_seconds) as client:
        response = client.get(
            settings.llm.base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        if response.status_code != 200:
            raise typer.BadParameter(f"模型列表请求失败：HTTP {response.status_code}")
        show(
            {
                "models": sorted(row["id"] for row in response.json()["data"]),
                "note": "列出不等于已验证生成兼容性或价格",
            }
        )


@app.command("run")
def run(
    product: OptPath,
    pool: OptPath,
    config: OptPath,
    output: OptPath,
    queries: Annotated[Path | None, typer.Option()] = None,
    demo: Annotated[bool, typer.Option("--demo")] = False,
):
    """执行新框架；--demo 完全离线且只保留原文，不宣称优化效果。"""
    settings = CompetitionConfig.model_validate(read(config))
    if demo:
        settings.llm.provider = "fake"
        if queries is None:
            raise typer.BadParameter("Demo需提供 --queries")
        provider = DemoProvider()
    else:
        if settings.llm.provider != "openai_compatible" or not settings.llm.model:
            raise typer.BadParameter("真实运行需配置openai_compatible和model；流程演示使用--demo")
        provider = build_llm_provider(AppConfig(llm=settings.llm))
    try:
        report = CompetitionPipeline(settings, provider).run(
            CompetitionProduct.model_validate(read(product)),
            PublicPool.model_validate(read(pool)),
            output,
            QueryDataset.model_validate(read(queries)) if queries else None,
        )
    except Exception as exc:
        typer.echo(
            f"运行停止：{type(exc).__name__}；已产生的中间结果保留于 {output.resolve()}", err=True
        )
        raise typer.Exit(1) from exc
    show(
        {
            "output": str(output.resolve()),
            "candidate_id": report["candidate_id"],
            "evaluation_kind": report["evaluation_kind"],
        }
    )


@app.command("package")
def package(manifest: OptPath, output: OptPath):
    """按显式映射生成根目录TXT的answer.zip；只做格式和静态内容检查。"""
    spec = read(manifest)
    files = {pid: (manifest.parent / path).resolve() for pid, path in spec["files"].items()}
    result = package_answer(files, spec["opened_products"], output)
    show({"output": str(output.resolve()), **result})


@app.command("audit")
def audit(archive: OptPath, opened: Annotated[int, typer.Option(min=1, max=4)]):
    result = audit_zip(archive, [f"t{i}" for i in range(1, opened + 1)])
    show(result)
    if not result["passed"]:
        raise typer.Exit(1)


@app.command("score-online")
def score_online(input_path: Annotated[Path, typer.Option("--input")]):
    """导入完整30*m查询全集和回答，汇总本队所有被推荐产品。"""
    spec = read(input_path)
    expected = [f"t{i}" for i in range(1, spec["opened_count"] + 1)]
    universe = spec["query_ids_by_product"]
    if not 1 <= spec["opened_count"] <= 4 or set(universe) != set(expected):
        raise typer.BadParameter("必须为每个已开放产品提供完整30条Query ID")
    if any(len(ids) != 30 for ids in universe.values()):
        raise typer.BadParameter("每产品必须30条Query ID")
    online = aggregate_online(
        {qid: Ranking.model_validate(value) for qid, value in spec["answers"].items()},
        [qid for pid in expected for qid in universe[pid]],
        set(spec["owned_product_ids"]),
    )
    show(
        {
            "online": online,
            "combined": combined_score(online, spec["offline_score"])
            if "offline_score" in spec
            else None,
            "source": spec["source"],
        }
    )


@app.command("lean-plan")
def lean_plan(config: OptPath):
    """三系列九候选及分阶段成本上界；不请求模型。"""
    from geo.competition.lean import LeanConfig

    settings = LeanConfig.model_validate(read(config))
    c = settings.competition
    ranking_jobs = (
        3 * settings.opt_rank_queries
        + 3 * settings.val_rank_queries
        + 6 * len(c.judges) * (2 if settings.reverse_final else 1)
    )
    show(
        {
            "writers": 9,
            "families": [r.family for r in c.generators],
            "shared_intent_query_calls": 3,
            "maximum_query_quality_retry": 1,
            "ranking_jobs_upper_bound": ranking_jobs,
            "logical_call_upper_bound": 4
            + 9 * (1 + c.repair_attempts) * 5
            + ranking_jobs * (1 + c.ranking_retries),
            "configured_call_cap": c.llm.max_total_calls,
            "reserved_token_cap": c.llm.max_total_tokens,
            "retrieval_llm_calls": 0,
            "pool_sizes": settings.crowded.sizes,
            "note": "上界不是额外消费授权；未召回不调用推荐，默认只对入围稿进行付费重排。",
        }
    )


@app.command("lean-run")
def lean_run(
    product: OptPath,
    seeds: OptPath,
    config: OptPath,
    output: OptPath,
    demo: bool = False,
    resume: bool = False,
    prepare_only: bool = False,
    market: Annotated[Path | None, typer.Option(help="共同需求及多产品背景配置JSON")] = None,
):
    """源侧RAID、九候选、拥挤池检索/推荐两阶段；可仅准备意图与压力池。"""
    from geo.competition.crowded import load_seeds
    from geo.competition.lean import LeanConfig, LeanPipeline
    from geo.competition.lean_demo import LeanDemoProvider

    settings = LeanConfig.model_validate(read(config))
    item = CompetitionProduct.model_validate(read(product))
    if demo:
        settings.competition.llm.provider = "fake"
        seed = load_seeds(seeds, item)[0]
        provider = LeanDemoProvider(seed["text"], read(Path(seed["check"])))
    else:
        provider = build_llm_provider(AppConfig(llm=settings.competition.llm))
    try:
        report = LeanPipeline(settings, provider).run(
            item, seeds, output, resume=resume, prepare_only=prepare_only, market_path=market
        )
    except Exception as exc:
        # Do not overwrite the state of an unrelated existing run after an input mismatch.
        typer.echo(f"运行停止：{type(exc).__name__}；中间结果保留于 {output.resolve()}", err=True)
        raise typer.Exit(1) from exc
    show(
        {
            "output": str(output.resolve()),
            "is_mock": report["is_mock"],
            "selected": report.get("selected"),
            "status": report.get("status", "complete"),
            "official_score": None,
        }
    )


@app.command("lean-fuse")
def lean_fuse(source: OptPath, config: OptPath, output: OptPath, demo: bool = False):
    """复用九稿运行，额外生成一份三策略融合稿；按同一验证协议决定是否采用。"""
    from geo.competition.lean import LeanConfig
    from geo.competition.lean_demo import LeanDemoProvider
    from geo.competition.lean_fusion import LeanFusion

    settings = LeanConfig.model_validate(read(config))
    if demo:
        settings.competition.llm.provider = "fake"
        report = read(source / "report.json")
        cid = report["selected"]
        candidate = read(source / f"candidates/{cid}.json")
        provider = LeanDemoProvider(candidate["text"], read(source / f"checks/{cid}.json"))
    else:
        provider = build_llm_provider(AppConfig(llm=settings.competition.llm))
    try:
        report = LeanFusion(settings, provider).run(source, output)
    except Exception as exc:
        typer.echo(f"融合停止：{type(exc).__name__}；中间结果保留于 {output.resolve()}", err=True)
        raise typer.Exit(1) from exc
    show(
        {
            "selected": report["selected"],
            "fusion_passed": report["fusion_passed"],
            "is_mock": report["is_mock"],
            "output": str(output.resolve()),
        }
    )
