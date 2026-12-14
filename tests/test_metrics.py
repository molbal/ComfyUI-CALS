from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Iterator

from aiohttp.test_utils import TestClient, TestServer

from cals.api.metrics import MetricsRegistry
from cals.api.protocol import parse_chat_request
from cals.api.routes import create_openai_app
from cals.api.service import OpenAIService
from helpers import make_config
from test_api import FakeManager, FakeRuntime


class UsageStreamRuntime(FakeRuntime):
    """Streams like llama-server: token counts ride on the final chunk only."""

    def __init__(self, final: dict[str, Any]) -> None:
        super().__init__()
        self.final = final

    def stream(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        for chunk in super().stream(path, payload):
            if chunk["choices"][0].get("finish_reason") is not None:
                chunk = {**chunk, **self.final}
            yield chunk


def make_service(tmp_path: Path) -> tuple[OpenAIService, FakeManager]:
    config, paths = make_config(tmp_path)
    manager = FakeManager()
    return OpenAIService(config, paths, manager), manager


def test_streaming_records_tokens_from_the_final_chunk(tmp_path: Path) -> None:
    async def run() -> str:
        service, manager = make_service(tmp_path)
        manager.runtime = UsageStreamRuntime(
            {
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                "timings": {"prompt_n": 11, "prompt_ms": 40, "cache_n": 5, "predicted_n": 7, "predicted_ms": 120},
            }
        )
        request = parse_chat_request({"messages": [{"role": "user", "content": "hello"}], "stream": True})
        async for _ in service.stream_chat_completion(request):
            pass
        return service.render_metrics()

    body = asyncio.run(run())

    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="prompt"} 11' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="completion"} 7' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="cached"} 5' in body
    assert 'cals_request_timing_seconds{endpoint="chat_completions",model="target",phase="generation",quantile="0.5"}' in body


def test_timings_cover_responses_without_usage(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    response = {
        "choices": [],
        "timings": {"prompt_n": 3, "prompt_ms": 10, "cache_n": 2, "predicted_n": 9, "predicted_ms": 90},
    }

    service._observe_usage("chat_completions", "target", response)
    body = service.render_metrics()

    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="prompt"} 3' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="completion"} 9' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="cached"} 2' in body


def test_tokens_are_counted_per_model(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)

    service._observe_usage("chat_completions", "alpha", {"usage": {"prompt_tokens": 4, "completion_tokens": 2}})
    service._observe_usage("chat_completions", "beta", {"usage": {"prompt_tokens": 40, "completion_tokens": 20}})
    body = service.render_metrics()

    assert 'cals_tokens_total{endpoint="chat_completions",model="alpha",kind="prompt"} 4' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="beta",kind="prompt"} 40' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="alpha",kind="completion"} 2' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="beta",kind="completion"} 20' in body


def test_metrics_registry_counts_requests_tokens_and_failures() -> None:
    metrics = MetricsRegistry()
    metrics.observe_request(endpoint="chat_completions", model="target", status="ok", duration_seconds=1.5)
    metrics.observe_request(endpoint="chat_completions", model="target", status="error", duration_seconds=0.5)
    metrics.observe_tokens(endpoint="chat_completions", model="target", kind="prompt", count=10)
    metrics.observe_tokens(endpoint="chat_completions", model="target", kind="completion", count=4)
    metrics.observe_failure(endpoint="chat_completions", model="target", error_type="ValueError")

    body = metrics.render(loaded_model="target", default_model="target")

    assert 'cals_requests_total{endpoint="chat_completions",model="target",status="ok"} 1' in body
    assert 'cals_requests_total{endpoint="chat_completions",model="target",status="error"} 1' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="prompt"} 10' in body
    assert 'cals_tokens_total{endpoint="chat_completions",model="target",kind="completion"} 4' in body
    assert 'cals_failures_total{endpoint="chat_completions",model="target",error_type="ValueError"} 1' in body
    assert 'cals_model_loaded{alias="target"} 1' in body
    assert "cals_uptime_seconds" in body


def test_metrics_endpoint_returns_prometheus_text(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            await client.post(
                "/cals/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}], "stream": False},
            )

            response = await client.get("/cals/metrics")
            body = await response.text()

            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/plain")
            assert "cals_requests_total" in body
            assert "cals_tokens_total" in body
        finally:
            await client.close()

    import asyncio

    asyncio.run(run())


def test_metrics_endpoint_available_when_unhealthy(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)
    service = OpenAIService(config, paths, None, startup_error=RuntimeError("startup failed"))

    async def run() -> None:
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.get("/cals/metrics")
            body = await response.text()
            assert response.status == 200
            assert "cals_uptime_seconds" in body
        finally:
            await client.close()

    import asyncio

    asyncio.run(run())