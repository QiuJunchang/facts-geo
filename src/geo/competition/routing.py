from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from copy import deepcopy

from geo.competition.models import CompetitionConfig, ModelRoute
from geo.models import AppConfig
from geo.services.llm import LLMProvider, build_llm_provider


class TrackedProvider:
    def __init__(self, provider, name, router):
        self.provider, self.name, self.router = provider, name, router

    def __getattr__(self, name):
        return getattr(self.provider, name)

    @property
    def usage_sink(self):
        return getattr(self.provider, "usage_sink", None)

    @usage_sink.setter
    def usage_sink(self, value):
        if hasattr(self.provider, "usage_sink"):
            self.provider.usage_sink = value

    def generate_structured(self, **kwargs):
        before = dict(getattr(self.provider, "usage", {}))
        repair_start = len(getattr(self.provider, "format_repairs", []))
        started = time.monotonic()
        status = "success"
        semaphore = self.router.semaphore(self.name)
        semaphore.acquire()
        try:
            return self.provider.generate_structured(**kwargs)
        except BaseException as exc:
            status = type(exc).__name__
            raise
        finally:
            after = getattr(self.provider, "usage", {})
            event = {
                "route": self.name,
                "model": getattr(self.provider, "model", "mock"),
                "response_schema": kwargs["response_model"].__name__,
                "payload_hash": hashlib.sha256(
                    json.dumps(kwargs["user_payload"], sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest(),
                "status": status,
                "format_repairs": getattr(
                    self.provider,
                    "last_call_repairs",
                    getattr(self.provider, "format_repairs", [])[repair_start:],
                ),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "usage_delta": dict(
                    getattr(
                        self.provider,
                        "last_call_usage",
                        {key: value - before.get(key, 0) for key, value in after.items()},
                    )
                ),
            }
            if status != "success" and getattr(self.provider, "last_invalid_output", None):
                event["protocol_error"] = self.provider.last_invalid_output
            try:
                with self.router.event_lock:
                    self.router.events.append(event)
                    if self.router.trace:
                        self.router.trace(event)
            finally:
                semaphore.release()


class ProviderRouter:
    """Model routes share atomic budgets; optional per-model request limits."""

    def __init__(self, config: CompetitionConfig, primary: LLMProvider, *, overrides=None):
        self.config = config
        self.trace = None
        self.events = []
        self.event_lock = threading.RLock()
        self.per_model_concurrency = 1
        self.semaphores = {}
        self.primary = TrackedProvider(primary, "primary", self)
        self.providers = {
            name: TrackedProvider(provider, name, self)
            for name, provider in (overrides or {}).items()
        }
        self.resolved_models = {}

    def semaphore(self, name):
        with self.event_lock:
            route = self.primary if name == "primary" else self.providers[name]
            # Aliases for the same endpoint/model must share a limit.
            key = (getattr(route, "base_url", "mock"), getattr(route, "model", "mock"))
            return self.semaphores.setdefault(
                key, threading.BoundedSemaphore(self.per_model_concurrency)
            )

    def get(self, route: ModelRoute | None) -> LLMProvider:
        if route is None:
            return self.primary
        if route.name in self.providers:
            provider = self.providers[route.name]
            self.resolved_models[route.name] = getattr(provider, "model", "mock")
            return provider
        if self.config.llm.provider == "fake":
            self.resolved_models[route.name] = "mock"
            provider = TrackedProvider(self.primary.provider, route.name, self)
            self.providers[route.name] = provider
            return provider
        settings = deepcopy(self.config.llm)
        settings.model = os.getenv(route.model_env, "") if route.model_env else route.model
        if not settings.model:
            raise ValueError(f"{route.name}: 请设置 model 或环境变量 {route.model_env}")
        settings.base_url = route.base_url or settings.base_url
        settings.api_key_env = route.api_key_env or settings.api_key_env
        if route.enable_thinking is not None:
            settings.enable_thinking = route.enable_thinking
        if route.wire_api:
            if route.wire_api != settings.wire_api:
                # Protocol-specific settings must not leak from the primary route.
                settings.reasoning_effort = None
            settings.wire_api = route.wire_api
        if route.reasoning_effort:
            settings.reasoning_effort = route.reasoning_effort
        if route.max_output_tokens:
            settings.max_output_tokens = route.max_output_tokens
        provider = build_llm_provider(AppConfig(llm=settings))
        # Reserve calls/tokens atomically BEFORE each network attempt, across all routes.
        provider.usage = self.primary.usage
        provider.usage_lock = self.primary.usage_lock
        provider.usage_sink = getattr(self.primary, "usage_sink", None)
        self.providers[route.name] = TrackedProvider(provider, route.name, self)
        self.resolved_models[route.name] = settings.model
        return self.providers[route.name]

    def preflight(self):
        for route in [*self.config.generators, *self.config.judges]:
            self.get(route)
        return self.resolved_models.copy()

    def set_usage_sink(self, sink):
        for provider in [self.primary, *self.providers.values()]:
            if hasattr(provider, "usage_sink"):
                provider.usage_sink = sink
