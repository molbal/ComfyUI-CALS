from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from aiohttp.test_utils import TestClient, TestServer

from cals.api.protocol import parse_chat_request, parse_completion_request
from cals.api.routes import create_openai_app
from cals.api.service import OpenAIService
from cals.lifecycle import QueueTicket
from helpers import make_config


class FakeTarget:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_chat_completion(self, **kwargs: Any) -> Any:
        self.calls.append(("chat", kwargs))
        if kwargs["stream"]:
            return iter(
                [
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "physical",
                        "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "physical",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    },
                ]
            )
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "physical",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }

    def create_completion(self, **kwargs: Any) -> Any:
        self.calls.append(("completion", kwargs))
        if kwargs["stream"]:
            return iter(
                [
                    {
                        "id": "cmpl-test",
                        "object": "text_completion",
                        "created": 1,
                        "model": "physical",
                        "choices": [{"index": 0, "text": "hello", "finish_reason": "stop", "logprobs": None}],
                    }
                ]
            )
        return {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 1,
            "model": "physical",
            "choices": [{"index": 0, "text": "hello", "finish_reason": "stop", "logprobs": None}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }


class FakeRuntime:
    def __init__(self) -> None:
        self.alias = "target"
        self.target = FakeTarget()
        self.performance_reset = False

    @staticmethod
    def cancellation_logits_processor(cancel_event: Any) -> str:
        return "cancel-processor"

    def reset_performance(self) -> None:
        self.performance_reset = True

    @staticmethod
    def performance() -> Any:
        return SimpleNamespace(
            prompt_tokens=2,
            prompt_tokens_per_second=100.0,
            generated_tokens=1,
            generation_tokens_per_second=50.0,
        )


class FakeManager:
    def __init__(self) -> None:
        self.runtime = FakeRuntime()
        self.aliases: list[str] = []
        self.unloaded = False

    @property
    def active_alias(self) -> str | None:
        return None if self.unloaded else self.runtime.alias

    @contextlib.contextmanager
    def inference(self, alias: str, cancel_event: Any | None = None, queue_ticket: Any | None = None):
        self.aliases.append(alias)
        if queue_ticket is not None:
            queue_ticket.wait()
        yield self.runtime, cancel_event or object()

    @staticmethod
    def reserve_generation() -> None:
        return None

    @staticmethod
    def cancel_reservation(ticket: Any | None) -> None:
        if ticket is not None:
            ticket.cancel()

    def cancel(self) -> None:
        pass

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


def test_request_sampling_overrides_yaml_defaults(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    request = parse_chat_request(
        {
            "model": "target",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.2,
            "max_completion_tokens": 7,
            "top_k": 1,
            "min_p": 0.1,
            "typical_p": 0.9,
            "repetition_penalty": 1.2,
        }
    )

    response = service.run_chat_completion(request)

    assert response["model"] == "target"
    kwargs = manager.runtime.target.calls[-1][1]
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 7
    assert kwargs["top_k"] == 1
    assert kwargs["min_p"] == 0.1
    assert kwargs["typical_p"] == 0.9
    assert kwargs["repeat_penalty"] == 1.2
    assert kwargs["logits_processor"] == "cancel-processor"
    assert "stopping_criteria" not in kwargs


def test_chat_tools_and_named_choice_are_forwarded(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    tool_choice = {"type": "function", "function": {"name": "get_weather"}}
    request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "What is the weather in Berlin?"}],
            "tools": tools,
            "tool_choice": tool_choice,
        }
    )

    service.run_chat_completion(request)

    kwargs = manager.runtime.target.calls[-1][1]
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == tool_choice

    stream_request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "What is the weather in Berlin?"}],
            "tools": tools,
            "tool_choice": tool_choice,
            "stream": True,
        }
    )

    async def collect_stream() -> list[dict[str, Any]]:
        return [chunk async for chunk in service.stream_chat_completion(stream_request)]

    assert asyncio.run(collect_stream())
    stream_kwargs = manager.runtime.target.calls[-1][1]
    assert stream_kwargs["stream"] is True
    assert stream_kwargs["tools"] == tools
    assert stream_kwargs["tool_choice"] == tool_choice


@pytest.mark.parametrize(
    "payload",
    [
        {"tools": {}},
        {"tools": [{"type": "custom", "function": {}}]},
        {"tools": [{"type": "function", "function": {"name": "", "parameters": {}}}]},
        {"tools": [{"type": "function", "function": {"name": "lookup"}}]},
        {"tool_choice": "sometimes"},
        {"tool_choice": "auto"},
        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
    ],
)
def test_rejects_invalid_tool_configuration(payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hello"}],
                **payload,
            }
        )


def test_null_sampling_fields_use_yaml_defaults(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    request = parse_completion_request(
        {
            "prompt": "hello",
            "temperature": None,
            "max_tokens": None,
            "stop": None,
        }
    )

    service.run_text_completion(request)

    kwargs = manager.runtime.target.calls[-1][1]
    assert kwargs["temperature"] == 0.7
    assert kwargs["max_tokens"] == 32
    assert kwargs["stop"] == []


def test_generation_logs_native_prompt_and_decode_speed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    service, _ = make_service(tmp_path)
    service.run_text_completion(parse_completion_request({"prompt": "hello"}))

    stderr = capsys.readouterr().err
    assert "CALS target prompt processing" in stderr
    assert "CALS target text generation" in stderr
    assert "100.00 tok/s" in stderr
    assert "50.00 tok/s" in stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", -0.1),
        ("top_p", 1.1),
        ("top_k", -1),
        ("min_p", -0.1),
        ("typical_p", 1.1),
        ("repeat_penalty", 0),
        ("presence_penalty", 2.1),
        ("frequency_penalty", -2.1),
    ],
)
def test_rejects_out_of_range_sampling_overrides(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        parse_completion_request({"prompt": "hello", field: value})


def test_repeat_penalty_alias_conflict_and_repeat_window_rejection() -> None:
    with pytest.raises(ValueError, match="cannot disagree"):
        parse_completion_request(
            {
                "prompt": "hello",
                "repeat_penalty": 1.1,
                "repetition_penalty": 1.2,
            }
        )
    with pytest.raises(ValueError, match="configuration-only"):
        parse_completion_request({"prompt": "hello", "repeat_last_n": 32})


def test_streaming_delegates_chunks_and_alias(tmp_path: Path) -> None:
    async def run() -> None:
        service, _ = make_service(tmp_path)
        request = parse_completion_request({"prompt": "hello", "stream": True})
        chunks = [chunk async for chunk in service.stream_text_completion(request)]
        assert chunks[0]["model"] == "target"
        assert chunks[0]["choices"][0]["text"] == "hello"

    asyncio.run(run())


def test_http_text_stream_is_incremental(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)

        def delayed_completion(**kwargs: Any) -> Iterator[dict[str, Any]]:
            def chunks() -> Iterator[dict[str, Any]]:
                yield {
                    "id": "cmpl-test",
                    "object": "text_completion",
                    "created": 1,
                    "model": "physical",
                    "choices": [{"index": 0, "text": "first", "finish_reason": None, "logprobs": None}],
                }
                time.sleep(0.3)
                yield {
                    "id": "cmpl-test",
                    "object": "text_completion",
                    "created": 1,
                    "model": "physical",
                    "choices": [{"index": 0, "text": "second", "finish_reason": "stop", "logprobs": None}],
                }

            return chunks()

        manager.runtime.target.create_completion = delayed_completion
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(
                "/cals/v1/completions",
                json={"prompt": "hello", "stream": True},
            )
            first_event = await asyncio.wait_for(response.content.readuntil(b"\n\n"), timeout=0.15)
            assert b'"text": "first"' in first_event
            remaining = await response.text()
            assert '"text": "second"' in remaining
            assert "data: [DONE]" in remaining
        finally:
            await client.close()

    asyncio.run(run())


def test_stream_disconnect_cancels_queued_reservation(tmp_path: Path) -> None:
    async def run() -> None:
        service, _ = make_service(tmp_path)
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

    asyncio.run(run())


def test_http_routes_models_free_cors_and_sse(tmp_path: Path) -> None:
    async def run() -> None:
        service, manager = make_service(tmp_path)
        app = create_openai_app(service, "/cals")
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            health = await client.get("/cals/v1/health")
            assert health.status == 200
            assert (await health.json())["loaded_model"] == "target"

            models = await client.get("/cals/v1/models")
            model_data = await models.json()
            assert [model["id"] for model in model_data["data"]] == ["target"]
            assert "path" not in model_data["data"][0]

            missing = await client.get("/cals/v1/models/target.gguf")
            assert missing.status == 404

            preflight = await client.options("/cals/v1/chat/completions")
            assert preflight.status == 204
            assert preflight.headers["Access-Control-Allow-Origin"] == "*"

            chat = await client.post(
                "/cals/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            assert chat.status == 200
            assert (await chat.json())["model"] == "target"

            stream = await client.post(
                "/cals/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
            )
            body = await stream.text()
            assert "chat.completion.chunk" in body
            assert "data: [DONE]" in body

            freed = await client.post("/cals/v1/models/free")
            assert freed.status == 200
            assert (await freed.json()) == {"status": "ok", "unloaded": True}
            assert manager.unloaded
        finally:
            await client.close()

    asyncio.run(run())


def test_unhealthy_service_reports_and_logs_startup_error(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        service = OpenAIService(None, None, None, startup_error=RuntimeError("missing binding"))
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            caplog.set_level(logging.ERROR, logger="cals.api.routes")
            health = await client.get("/cals/health")
            assert health.status == 503
            assert (await health.json())["error"] == "missing binding"

            request = await client.post(
                "/cals/v1/completions",
                json={"prompt": "hello"},
            )
            assert request.status == 503
            assert "CALS health check failed: missing binding" in caplog.text
            assert "CALS service unavailable: missing binding" in caplog.text
        finally:
            await client.close()

    asyncio.run(run())
