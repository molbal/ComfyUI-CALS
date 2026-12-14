from __future__ import annotations

from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from cals.api.metrics import MetricsRegistry
from cals.api.routes import create_openai_app
from cals.api.service import OpenAIService
from helpers import make_config
from test_api import FakeManager


def make_service(tmp_path: Path) -> tuple[OpenAIService, FakeManager]:
    config, paths = make_config(tmp_path)
    manager = FakeManager()
    return OpenAIService(config, paths, manager), manager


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