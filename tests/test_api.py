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
from cals.errors import CalsUnavailableError
from cals.lifecycle import QueueTicket
from cals.runtime import RuntimeStartup
from helpers import make_config, make_vllm_config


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
        self.preflight_aliases: list[str] = []
        self.preflight_error: Exception | None = None
        self.startup_status: dict[str, Any] | None = None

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

    def preflight(self, alias: str) -> None:
        self.preflight_aliases.append(alias)
        if self.preflight_error is not None:
            raise self.preflight_error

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
            "stream": False,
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


def test_omitted_stream_uses_sse_for_chat_and_completions(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            for endpoint, request, upstream_path in (
                (
                    "/cals/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hello"}]},
                    "/v1/chat/completions",
                ),
                (
                    "/cals/v1/completions",
                    {"prompt": "hello"},
                    "/v1/completions",
                ),
            ):
                response = await client.post(endpoint, json=request)
                body = await response.text()

                assert response.status == 200
                assert response.content_type == "text/event-stream"
                assert '"model": "target"' in body
                assert body.count("data: ") == 3
                assert body.endswith("data: [DONE]\n\n")
                assert manager.runtime.calls[-1] == (
                    upstream_path,
                    {
                        "model": "target",
                        **({"messages": request["messages"]} if "messages" in request else {"prompt": request["prompt"]}),
                        "stream": True,
                        **service.config.models["target"].sampling.request_kwargs(),
                    },
                )
        finally:
            await client.close()

    asyncio.run(run())


def test_explicit_false_uses_json_for_chat_and_completions(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            for endpoint, request, upstream_path in (
                (
                    "/cals/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hello"}], "stream": False},
                    "/v1/chat/completions",
                ),
                (
                    "/cals/v1/completions",
                    {"prompt": "hello", "stream": False},
                    "/v1/completions",
                ),
            ):
                response = await client.post(endpoint, json=request)
                body = await response.json()

                assert response.status == 200
                assert response.content_type == "application/json"
                assert body["model"] == "target"
                assert manager.runtime.calls[-1] == (
                    upstream_path,
                    {
                        "model": "target",
                        **({"messages": request["messages"]} if "messages" in request else {"prompt": request["prompt"]}),
                        "stream": False,
                        **service.config.models["target"].sampling.request_kwargs(),
                    },
                )
        finally:
            await client.close()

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


def test_active_tools_are_forwarded_and_llama_admission_rejects_excessive_schemas(tmp_path: Path) -> None:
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


def test_unavailable_vllm_alias_fails_before_queue_admission(tmp_path: Path) -> None:
    async def run() -> None:
        config, paths = make_vllm_config(tmp_path)
        manager = FakeManager()
        manager.preflight_error = CalsUnavailableError("CALS vllm profile for 'qwen38' requires vLLM 0.28.x.")
        service = OpenAIService(config, paths, manager)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/chat/completions",
                json={"model": "qwen38", "messages": [{"role": "user", "content": "hello"}]},
            )
            body = await response.json()
        finally:
            await client.close()

        assert response.status == 503
        assert body["error"]["code"] == "service_unavailable"
        assert manager.reservations == 0
        assert service.health()["status"] == "ok"

    asyncio.run(run())


def test_vllm_model_with_disabled_tools_rejects_before_queue_admission(tmp_path: Path) -> None:
    async def run() -> None:
        config, paths = make_vllm_config(tmp_path, tools=False)
        manager = FakeManager()
        service = OpenAIService(config, paths, manager)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                },
            )
            body = await response.json()
        finally:
            await client.close()

        assert response.status == 400
        assert "tools disabled" in body["error"]["message"]
        assert manager.reservations == 0
        assert manager.preflight_aliases == []

    asyncio.run(run())


def test_vllm_forwards_active_catalogs_beyond_llama_grammar_limits(tmp_path: Path) -> None:
    async def run() -> None:
        config, paths = make_vllm_config(tmp_path)
        manager = FakeManager()
        service = OpenAIService(config, paths, manager)
        schema: dict[str, Any] = {
            "type": "array",
            "description": "x" * MAX_TOOL_SCHEMA_BYTES,
            "maxItems": 17,
            "items": {
                "type": "object",
                "properties": {
                    f"field_{index}": {"type": "string"}
                    for index in range(33)
                },
                "allOf": [{"type": "object"} for _ in range(33)],
            },
        }
        nested: dict[str, Any] = {"type": "string"}
        for index in range(MAX_TOOL_SCHEMA_DEPTH + 1):
            nested = {"type": "object", "properties": {f"level_{index}": nested}}
        schema["items"]["properties"]["nested"] = nested
        tools = [
            {
                "type": "function",
                "function": {"name": f"tool_{index}", "parameters": schema},
            }
            for index in range(MAX_ACTIVE_TOOLS + 1)
        ]
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "tools": tools,
                    "tool_choice": "auto",
                },
            )
            body = await response.json()
        finally:
            await client.close()

        assert response.status == 200
        assert body["model"] == "qwen38"
        assert manager.preflight_aliases == ["qwen38", "qwen38"]
        assert manager.runtime.calls[-1][1]["tools"] == tools
        assert manager.runtime.calls[-1][1]["tool_choice"] == "auto"

    asyncio.run(run())


def test_speculative_vllm_omits_inert_sampling_and_rejects_unsupported_values_before_queue(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        config, paths = make_vllm_config(tmp_path)
        manager = FakeManager()
        service = OpenAIService(config, paths, manager)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            default = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                },
            )
            assert default.status == 200
            assert "min_p" not in manager.runtime.calls[-1][1]
            assert "logit_bias" not in manager.runtime.calls[-1][1]

            inert = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "min_p": 0,
                    "logit_bias": {},
                },
            )
            assert inert.status == 200
            assert "min_p" not in manager.runtime.calls[-1][1]
            assert "logit_bias" not in manager.runtime.calls[-1][1]

            stream = service.stream_chat_completion(
                parse_chat_request(
                    {
                        "model": "qwen38",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": True,
                        "min_p": 0,
                        "logit_bias": {},
                    }
                )
            )
            assert [chunk async for chunk in stream]
            assert "min_p" not in manager.runtime.calls[-1][1]
            assert "logit_bias" not in manager.runtime.calls[-1][1]

            reservations = manager.reservations
            preflights = list(manager.preflight_aliases)
            min_p = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "min_p": 0.1,
                },
            )
            min_p_body = await min_p.json()
            logit_bias = await client.post(
                "/cals/v1/chat/completions",
                json={
                    "model": "qwen38",
                    "messages": [{"role": "user", "content": "hello"}],
                    "logit_bias": {"42": 1},
                },
            )
            logit_bias_body = await logit_bias.json()
        finally:
            await client.close()

        assert min_p.status == 400
        assert "min_p" in min_p_body["error"]["message"]
        assert "speculative decoding" in min_p_body["error"]["message"]
        assert logit_bias.status == 400
        assert "logit_bias" in logit_bias_body["error"]["message"]
        assert manager.reservations == reservations
        assert manager.preflight_aliases == preflights

    asyncio.run(run())


def test_non_speculative_vllm_forwards_logit_bias_while_llama_behavior_is_unchanged(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path, speculative_mode="off", min_p=0.05)
    manager = FakeManager()
    service = OpenAIService(config, paths, manager)
    request = parse_chat_request(
        {
            "model": "qwen38",
            "messages": [{"role": "user", "content": "hello"}],
            "min_p": 0.2,
            "logit_bias": {"42": 1},
        }
    )
    service.run_chat_completion(request)

    assert manager.runtime.calls[-1][1]["min_p"] == 0.2
    assert manager.runtime.calls[-1][1]["logit_bias"] == {"42": 1}

    llama_service, llama_manager = make_service(tmp_path)
    llama_request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "min_p": 0.2,
            "logit_bias": {"42": 1},
        }
    )
    llama_service.run_chat_completion(llama_request)

    assert llama_manager.runtime.calls[-1][1]["min_p"] == 0.2
    assert "logit_bias" not in llama_manager.runtime.calls[-1][1]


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
def test_llama_active_tool_schema_limits_apply_before_manager_preflight(
    tmp_path: Path,
    schema: dict[str, Any],
) -> None:
    service, manager = make_service(tmp_path)
    request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": schema}}],
            "tool_choice": "auto",
        }
    )

    with pytest.raises(ValueError, match="tools"):
        service.preflight_alias("target", request.tools)

    assert manager.preflight_aliases == []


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


def test_health_reports_selected_runner_startup_without_claiming_readiness(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    startup = RuntimeStartup("target", "llama_server")
    startup.note_output("Loading model", "loading_model")
    manager.startup_status = startup.snapshot()

    health = service.health()

    assert health["status"] == "starting"
    assert health["loaded_model"] is None
    assert health["startup"]["alias"] == "target"
    assert health["startup"]["runner"] == "llama_server"
    assert health["startup"]["phase"] == "loading_model"
