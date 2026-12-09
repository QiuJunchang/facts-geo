"""Private credential bridge; only launches the two task-specific worker scripts."""

import getpass
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    key = os.environ.get("GEO_LLM_API_KEY") or getpass.getpass("API credential (hidden): ")
    os.environ["GEO_LLM_API_KEY"] = key
    with httpx.Client(timeout=40) as client:
        response = client.get(
            "https://api.chatanywhere.tech/v1/models", headers={"Authorization": f"Bearer {key}"}
        )
        if response.status_code != 200:
            raise SystemExit(f"Model listing HTTP {response.status_code}; body omitted")
        models = sorted(row["id"] for row in response.json()["data"])
    print(
        json.dumps(
            {
                "models": [
                    m
                    for m in models
                    if any(
                        token in m
                        for token in ("6.1", "sonnet-4-6", "gemini-3", "qwen", "deepseek-v4.1")
                    )
                ]
            }
        ),
        flush=True,
    )
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        command = json.loads(line)
        if command["action"] == "exit":
            break
        script = {
            "probe": "scripts/probe_feedback_models.py",
            "run": "scripts/run_feedback_upgrade.py",
        }[command["action"]]
        result = subprocess.run(
            [sys.executable, script, *command.get("args", [])], cwd=ROOT, check=False
        )
        print(json.dumps({"worker": command["action"], "exit_code": result.returncode}), flush=True)


if __name__ == "__main__":
    main()
