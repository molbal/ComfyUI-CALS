from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from aiohttp.test_utils import TestClient, TestServer

from cals.api.protocol import (
    MAX_ACTIVE_TOOLS,
    MAX_TOOL_SCHEMA_BYTES,
    MAX_TOOL_SCHEMA_DEPTH,
    MAX_TOOL_STRING_BYTES,
    parse_chat_request,
    parse_completion_request,
)
from cals.api.routes import create_openai_app
from cals.api.service import OpenAIService
from cals.lifecycle import QueueTicket
from helpers import make_config


class FakeRuntime:
    def __init__(self) -> None:
        self.alias = "target"
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cancelled = False

    def reset_performance(self) -> None:
        return None

    @staticmethod
    def performance() -> Any:
        return SimpleNamespace(
            prompt_tokens=2,
            prompt_tokens_per_second=100.0,
            generated_tokens=1,
            generation_tokens_per_second=50.0,
        )

    def complete(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((path, payload))
        return {
            "id": "cmpl-test",
            "object": "chat.completion" if "chat" in path else "text_completion",
            "model": "private-alias",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            "timings": {"prompt_n": 2, "prompt_ms": 20, "predicted_n": 1, "predicted_ms": 20},
        }

    def stream(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        self.calls.append((path, payload))
        yield {
            "id": "cmpl-test",
            "object": "chat.completion.chunk" if "chat" in path else "text_completion",
            "model": "private-alias",
            "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
        }
        yield {
            "id": "cmpl-test",
            "object": "chat.completion.chunk" if "chat" in path else "text_completion",
            "model": "private-alias",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "timings": {"prompt_n": 2, "prompt_ms": 20, "predicted_n": 1, "predicted_ms": 20},
        }

    def cancel(self) -> None:
        self.cancelled = True


class FakeManager:
    def __init__(self) -> None:
        self.runtime = FakeRuntime()
        self.aliases: list[str] = []
        self.unloaded = False
        self.cancelled = False
        self.reservations = 0

    @property
    def active_alias(self) -> str | None:
        return None if self.unloaded else self.runtime.alias

    @contextlib.contextmanager
    def inference(self, alias: str, cancel_event: Any | None = None, queue_ticket: Any | None = None):
        self.aliases.append(alias)
        if queue_ticket is not None:
            queue_ticket.wait()
        yield self.runtime, cancel_event or object()

    def reserve_generation(self) -> None:
        self.reservations += 1
        return None

    @staticmethod
    def cancel_reservation(ticket: Any | None) -> None:
        if ticket is not None:
            ticket.cancel()

    def cancel(self) -> None:
        self.cancelled = True
        self.runtime.cancel()

    def unload(self) -> bool:
        changed = not self.unloaded
        self.unloaded = True
        return changed

    def close(self) -> bool:
        return self.unload()


def make_service(tmp_path: Path) -> tuple[OpenAIService, FakeManager]:
    config, paths = make_config(tmp_path)
    manager = FakeManager()
    return OpenAIService(config, paths, manager), manager


def test_non_streaming_proxy_builds_validated_payload_and_normalizes_alias(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.2,
            "max_completion_tokens": 7,
            "tools": tools,
            "tool_choice": "auto",
            "unknown_upstream_parameter": "must not be forwarded",
        }
    )

    response = service.run_chat_completion(request)
    path, payload = manager.runtime.calls[-1]

    assert response["model"] == "target"
    assert path == "/v1/chat/completions"
    assert payload == {
        "model": "target",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "typical_p": 1.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 64,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": None,
        "max_tokens": 7,
        "stop": [],
        "tools": tools,
        "tool_choice": "auto",
    }


def test_sse_proxy_forwards_chunks_normalizes_alias_and_terminates_done(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post("/cals/v1/completions", json={"prompt": "hello", "stream": True})
            body = await response.text()
        finally:
            await client.close()

        assert response.status == 200
        assert '"model": "target"' in body
        assert body.count("data: ") == 3
        assert body.endswith("data: [DONE]\n\n")
        assert manager.runtime.calls[-1] == (
            "/v1/completions",
            {
                "model": "target",
                "prompt": "hello",
                "stream": True,
                **service.config.models["target"].sampling.request_kwargs(),
            },
        )

    asyncio.run(run())


def test_tool_choice_none_strips_tools_for_json_and_sse(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        request = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": tools,
                "tool_choice": "none",
            }
        )

        response = service.run_chat_completion(request)
        assert response["choices"][0]["message"]["content"] == "hello"
        assert "tools" not in manager.runtime.calls[-1][1]
        assert "tool_choice" not in manager.runtime.calls[-1][1]

        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                    "tools": tools,
                    "tool_choice": "none",
                },
            )
            body = await response.text()
        finally:
            await client.close()

        assert response.status == 200
        assert body.endswith("data: [DONE]\n\n")
        assert "tools" not in manager.runtime.calls[-1][1]
        assert "tool_choice" not in manager.runtime.calls[-1][1]

    asyncio.run(run())


def test_active_tools_are_forwarded_and_admission_rejects_excessive_schemas(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
        request = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [tool],
                "tool_choice": "auto",
            }
        )
        service.run_chat_completion(request)
        assert manager.runtime.calls[-1][1]["tools"] == [tool]
        assert manager.runtime.calls[-1][1]["tool_choice"] == "auto"

        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [
                        {"type": "function", "function": {"name": f"tool_{index}", "parameters": {"type": "object"}}}
                        for index in range(MAX_ACTIVE_TOOLS + 1)
                    ],
                },
            )
            body = await response.json()
        finally:
            await client.close()

        assert response.status == 400
        assert body["error"]["type"] == "invalid_request_error"
        assert "tools" in body["error"]["message"]
        assert manager.reservations == 0
        assert len(manager.runtime.calls) == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "description": "x" * (MAX_TOOL_STRING_BYTES + 1)},
        {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "object", "properties": {"x": {"type": "string"}}}}}}}}}}}}}}},
        {
            "type": "object",
            "properties": {
                f"field_{index}": {"type": "string", "description": "x" * MAX_TOOL_STRING_BYTES}
                for index in range(13)
            },
        },
    ],
    ids=("string", "nesting", "schemas"),
)
def test_active_tool_schema_limits(schema: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="tools"):
        parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": schema}}],
                "tool_choice": "auto",
            }
        )


def test_stream_cancellation_closes_active_upstream_connection(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        request = parse_completion_request({"prompt": "hello", "stream": True})
        ticket = QueueTicket("queued")
        stream = service.stream_text_completion(request, ticket)
        read_task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0.05)
        read_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await read_task
        await stream.aclose()

        assert ticket.cancelled.is_set()
        assert manager.cancelled
        assert manager.runtime.cancelled

    asyncio.run(run())


def test_http_routes_expose_only_aliases_cors_and_unhealthy_diagnostics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            models = await client.get("/cals/v1/models")
            assert (await models.json())["data"][0]["id"] == "target"

            preflight = await client.options("/cals/v1/chat/completions")
            assert preflight.status == 204
            assert preflight.headers["Access-Control-Allow-Origin"] == "*"

            freed = await client.post("/cals/v1/models/free")
            assert (await freed.json()) == {"status": "ok", "unloaded": True}
            assert manager.unloaded
        finally:
            await client.close()

        unhealthy = OpenAIService(None, None, None, startup_error=RuntimeError("unsupported --spec-type draft-dflash"))
        client = TestClient(TestServer(create_openai_app(unhealthy)))
        await client.start_server()
        try:
            health = await client.get("/cals/health")
            assert health.status == 503
            assert (await health.json())["error"] == "unsupported --spec-type draft-dflash"
        finally:
            await client.close()

    caplog.set_level(logging.ERROR, logger="cals.api.routes")
    asyncio.run(run())
    assert "CALS health check failed: unsupported --spec-type draft-dflash" in caplog.text
