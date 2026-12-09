import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from geo.competition.concurrency import bounded_map
from geo.competition.models import CompetitionConfig, Draft, ModelRoute
from geo.competition.routing import ProviderRouter
from geo.services.llm import BudgetExceeded, OpenAICompatibleProvider


def provider(**kwargs):
    return OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="mock-model",
        api_key="dummy",
        max_retries=0,
        timeout_seconds=5,
        **kwargs,
    )


def call(llm, index):
    return llm.generate_structured(
        system_prompt="Return JSON",
        user_payload={"index": index},
        response_model=Draft,
        temperature=0,
    )


def response(request):
    index = json.loads(request.content)["messages"][1]["content"]
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": json.dumps({"text": index})}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        },
    )


def test_parallel_requests_cannot_exceed_shared_call_budget_or_mix_trace_usage():
    raw = provider(max_total_calls=3, max_total_tokens=1000000)
    raw._client = httpx.Client(transport=httpx.MockTransport(response))
    router = ProviderRouter(CompetitionConfig(), raw)
    router.per_model_concurrency = 8
    start = threading.Barrier(8)

    def run(index):
        start.wait(timeout=5)
        try:
            return call(router.primary, index)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, range(8)))
    assert sum(result is not None for result in results) == 3
    assert raw.usage["calls"] == 3
    assert raw.usage["reported_tokens"] == 15
    assert sum(event["usage_delta"].get("calls", 0) for event in router.events) == 3
    assert sum(event["usage_delta"].get("reported_tokens", 0) for event in router.events) == 15


def test_model_semaphore_bounds_network_requests_while_jobs_overlap():
    raw = provider()
    router = ProviderRouter(CompetitionConfig(), raw)
    router.per_model_concurrency = 2
    lock = threading.Lock()
    active = maximum = 0
    pair = threading.Barrier(2)

    def respond(request):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        pair.wait(timeout=5)
        time.sleep(0.01)
        with lock:
            active -= 1
        return response(request)

    raw._client = httpx.Client(transport=httpx.MockTransport(respond))
    results = bounded_map(lambda index: call(router.primary, index), range(8), 5)
    assert len(results) == 8
    assert maximum == 2
    assert [json.loads(result.text)["task_data"]["index"] for result in results] == list(range(8))


def test_bounded_scheduler_stops_scheduling_after_failure():
    calls = []

    def fail(index):
        calls.append(index)
        raise BudgetExceeded("stop")

    with pytest.raises(BudgetExceeded):
        bounded_map(fail, range(100), 1)
    assert calls == [0]


def test_parallel_requests_cannot_exceed_shared_token_reservation():
    raw = provider(max_total_calls=100, max_total_tokens=6000)
    raw._client = httpx.Client(transport=httpx.MockTransport(response))

    def run(index):
        try:
            return call(raw, index)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, range(8)))
    assert sum(result is not None for result in results) == 1
    assert raw.usage["reserved_tokens"] <= 6000


def test_distinct_model_routes_share_budget_lock_and_counters(monkeypatch):
    monkeypatch.setenv("GEO_CONCURRENCY_TEST_KEY", "dummy")
    cfg = CompetitionConfig.model_validate(
        {
            "llm": {
                "provider": "openai_compatible",
                "model": "mock-model",
                "api_key_env": "GEO_CONCURRENCY_TEST_KEY",
                "max_total_calls": 3,
                "max_total_tokens": 1000000,
            },
        }
    )
    raw = provider(max_total_calls=3, max_total_tokens=1000000)
    router = ProviderRouter(cfg, raw)
    router.per_model_concurrency = 4
    second = router.get(ModelRoute(name="other", model="other-model"))
    assert second.usage is raw.usage
    assert second.usage_lock is raw.usage_lock
    for llm in (raw, second.provider):
        llm._client = httpx.Client(transport=httpx.MockTransport(response))

    def run(index):
        try:
            return call(router.primary if index % 2 else second, index)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, range(8)))
    assert sum(result is not None for result in results) == 3
    assert raw.usage["calls"] == 3


@pytest.mark.parametrize("http_failure, expected_calls", [(True, 1), (False, 2)])
def test_transport_retries_can_be_disabled_without_disabling_json_retry(
    http_failure, expected_calls
):
    raw = provider()
    raw.max_retries = 1
    raw.transport_retries = 0
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            if http_failure:
                return httpx.Response(503)
            return httpx.Response(200, json={"choices": [{"message": {"content": "invalid JSON"}}]})
        return response(request)

    raw._client = httpx.Client(transport=httpx.MockTransport(respond))
    if http_failure:
        from geo.services.llm import LLMError

        with pytest.raises(LLMError):
            call(raw, 0)
    else:
        assert call(raw, 0).text
    assert len(requests) == expected_calls
