from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from geo.models import AppConfig, RunManifest

ModelT = TypeVar("ModelT", bound=BaseModel)


class RunStorage:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()

    @classmethod
    def create(
        cls,
        run_root: str | Path,
        *,
        product_id: str,
        fact_version: str,
        config: AppConfig,
        code_version: str,
    ) -> RunStorage:
        root = Path(run_root)
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
        run_dir = root / run_id
        if run_dir.exists():
            raise FileExistsError(f"run directory already exists: {run_dir}")
        run_dir.mkdir(parents=False)
        storage = cls(run_dir)
        for relative in (
            "inputs",
            "analysis",
            "intents",
            "candidates",
            "checks",
            "observations/raw",
            "evaluation",
        ):
            (storage.run_dir / relative).mkdir(parents=True, exist_ok=True)
        manifest = RunManifest(
            run_id=run_id,
            product_id=product_id,
            fact_version=fact_version,
            config=config,
            code_version=code_version,
        )
        storage.write_json("run.json", manifest, overwrite=False)
        return storage

    @classmethod
    def create_at(
        cls,
        run_dir: str | Path,
        *,
        product_id: str,
        fact_version: str,
        config: AppConfig,
        code_version: str,
    ) -> RunStorage:
        target = Path(run_dir).resolve()
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"run directory exists and is not empty: {target}")
        target.mkdir(parents=True, exist_ok=True)
        storage = cls(target)
        for relative in (
            "inputs",
            "analysis",
            "intents",
            "candidates",
            "checks",
            "observations/raw",
            "evaluation",
        ):
            (storage.run_dir / relative).mkdir(parents=True, exist_ok=True)
        manifest = RunManifest(
            run_id=target.name,
            product_id=product_id,
            fact_version=fact_version,
            config=config,
            code_version=code_version,
        )
        storage.write_json("run.json", manifest, overwrite=False)
        return storage

    @classmethod
    def open(cls, run_dir: str | Path) -> RunStorage:
        resolved = Path(run_dir).resolve()
        if not (resolved / "run.json").exists():
            raise FileNotFoundError(f"not a GEO run directory: {resolved}")
        return cls(resolved)

    def path(self, relative: str) -> Path:
        target = (self.run_dir / relative).resolve()
        if self.run_dir not in target.parents and target != self.run_dir:
            raise ValueError(f"path escapes run directory: {relative}")
        return target

    def write_json(self, relative: str, value: Any, *, overwrite: bool = False) -> Path:
        target = self.path(relative)
        if target.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite artifact: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, BaseModel):
            payload = value.model_dump(mode="json")
        elif isinstance(value, list) and all(isinstance(item, BaseModel) for item in value):
            payload = [item.model_dump(mode="json") for item in value]
        else:
            payload = value
        target.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                default=lambda item: (
                    item.model_dump(mode="json") if isinstance(item, BaseModel) else str(item)
                ),
            )
            + "\n",
            encoding="utf-8",
        )
        return target

    def write_models(
        self,
        relative: str,
        values: list[BaseModel],
        *,
        overwrite: bool = False,
    ) -> Path:
        return self.write_json(relative, values, overwrite=overwrite)

    def read_json(self, relative: str) -> Any:
        target = self.path(relative)
        if not target.exists():
            raise FileNotFoundError(f"artifact not found: {target}")
        return json.loads(target.read_text(encoding="utf-8"))

    def read_model(self, relative: str, model: type[ModelT]) -> ModelT:
        return model.model_validate(self.read_json(relative))

    def read_models(self, relative: str, model: type[ModelT]) -> list[ModelT]:
        raw = self.read_json(relative)
        return [model.model_validate(item) for item in raw]

    def append_jsonl(self, relative: str, value: BaseModel | dict[str, Any]) -> Path:
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return target

    def trace(
        self,
        *,
        stage: str,
        agent: str,
        status: str,
        input_hash: str = "",
        output_path: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.append_jsonl(
            "trace.jsonl",
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "stage": stage,
                "agent": agent,
                "status": status,
                "input_hash": input_hash,
                "output_path": output_path,
                "details": details or {},
            },
        )

    def update_manifest(
        self,
        *,
        stage: str,
        completed: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        manifest = self.read_model("run.json", RunManifest)
        manifest.stage = stage
        if completed:
            manifest.completed_at = datetime.now(UTC)
        if details:
            manifest.details.update(details)
        self.write_json("run.json", manifest, overwrite=True)

    @staticmethod
    def hash_value(value: Any) -> str:
        payload = to_jsonable_python(value)
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
