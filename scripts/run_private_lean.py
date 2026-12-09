"""Private credential prompt for the lean pipeline; keys never enter files or argv."""

import argparse
import getpass
import json
import os
from pathlib import Path

from geo.competition.lean import LeanConfig, LeanPipeline
from geo.competition.models import CompetitionProduct
from geo.models import AppConfig
from geo.services.llm import build_llm_provider
from geo.services.yaml_compat import safe_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["product", "seeds", "config", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--market", type=Path)
    args = parser.parse_args()
    settings = LeanConfig.model_validate(safe_load(args.config.read_text(encoding="utf-8")))
    product = CompetitionProduct.model_validate_json(args.product.read_text(encoding="utf-8"))
    name = settings.competition.llm.api_key_env
    if not os.getenv(name):
        os.environ[name] = getpass.getpass("API credential (hidden): ")
    provider = build_llm_provider(AppConfig(llm=settings.competition.llm))
    report = LeanPipeline(settings, provider).run(
        product,
        args.seeds,
        args.output,
        resume=args.resume,
        prepare_only=args.prepare_only,
        market_path=args.market,
    )
    print(
        json.dumps(
            {
                "status": report.get("status", "complete"),
                "is_mock": report["is_mock"],
                "output": str(args.output.resolve()),
                "usage": provider.usage,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
