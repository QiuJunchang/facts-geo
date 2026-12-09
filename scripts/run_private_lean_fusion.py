"""Private credential prompt for one additional mixed-strategy candidate."""

import argparse
import getpass
import json
import os
from pathlib import Path

from geo.competition.lean import LeanConfig
from geo.competition.lean_fusion import LeanFusion
from geo.models import AppConfig
from geo.services.llm import build_llm_provider
from geo.services.yaml_compat import safe_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "output", "config"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = LeanConfig.model_validate(safe_load(args.config.read_text(encoding="utf-8")))
    key = config.competition.llm.api_key_env
    if not os.getenv(key):
        os.environ[key] = getpass.getpass("API credential (hidden): ")
    provider = build_llm_provider(AppConfig(llm=config.competition.llm))
    report = LeanFusion(config, provider).run(args.source, args.output)
    print(json.dumps({k: report[k] for k in ["selected", "fusion_passed", "usage"]}))


if __name__ == "__main__":
    main()
