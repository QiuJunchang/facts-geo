"""Run one independent product; keep credentials in this process only."""

import argparse
import getpass
import json
import os
from pathlib import Path

from geo.competition.models import CompetitionConfig, CompetitionProduct, PublicPool, QueryDataset
from geo.competition.pipeline import CompetitionPipeline
from geo.models import AppConfig
from geo.services.llm import build_llm_provider
from geo.services.yaml_compat import safe_load


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "product", "queries", "pool", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = CompetitionConfig.model_validate(safe_load(args.config.read_text(encoding="utf-8")))
    product = CompetitionProduct.model_validate(read(args.product))
    pool = PublicPool.model_validate(read(args.pool))
    queries = QueryDataset.model_validate(read(args.queries))
    if not os.getenv(cfg.llm.api_key_env):
        os.environ[cfg.llm.api_key_env] = getpass.getpass("API credential (hidden): ")
    provider = build_llm_provider(AppConfig(llm=cfg.llm))
    pipeline = CompetitionPipeline(cfg, provider)
    pipeline.router.preflight()
    for route in [pipeline.router.primary, *pipeline.router.providers.values()]:
        route.provider.transport_retries = 0
    report = pipeline.run(product, pool, args.output, queries)
    print(
        json.dumps({"selected": report["candidate_id"], "output": str(args.output.resolve())}),
        flush=True,
    )


if __name__ == "__main__":
    main()
