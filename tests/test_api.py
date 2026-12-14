from __future__ import annotations

import asyncio
import contextlib
import logging
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from aiohttp.test_utils import TestClient, TestServer

from cals.api.native_tools import (
    parse_native_tool_calls,
    parse_native_tool_response,
    transform_native_tool_response,
    transform_native_tool_stream,
    native_tool_messages,
)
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
from cals.config import CalsConfig, ModelConfig
from cals.errors import CalsUnavailableError
from cals.lifecycle import QueueTicket
from cals.runtime import RuntimeStartup
from helpers import make_config


class FakeRuntime:
    def __init__(self) -> None:
        self.alias = "target"
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cancelled = False
        self.chat_content = "hello"
        self.stream_contents = ["hello"]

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
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.chat_content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            "timings": {"prompt_n": 2, "prompt_ms": 20, "predicted_n": 1, "predicted_ms": 20},
        }

    def stream(self, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        self.calls.append((path, payload))
        for content in self.stream_contents:
            yield {
                "id": "cmpl-test",
                "object": "chat.completion.chunk" if "chat" in path else "text_completion",
                "model": "private-alias",
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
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


def test_omitted_stream_uses_sse_for_chat_and_completions(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="cals.api.service")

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
    messages = [record.getMessage() for record in caplog.records]
    assert any("stream worker started" in message for message in messages)
    assert any("queue/model ready" in message for message in messages)
    assert any("first upstream SSE chunk" in message for message in messages)
    assert any("upstream stream completed" in message for message in messages)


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


def test_native_llama_tools_use_prompt_instructions_and_convert_json_response(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True)
    manager = FakeManager()
    manager.runtime.chat_content = (
        '<tool_call><function=get_weather><parameter=city>"Paris"</parameter>'
        "<parameter=units>metric</parameter></function></tool_call>"
    )
    service = OpenAIService(config, paths, manager)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                },
            },
        }
    ]

    response = service.run_chat_completion(
        parse_chat_request(
            {
                "messages": [{"role": "user", "content": "weather?"}],
                "stream": False,
                "tools": tools,
                "tool_choice": "auto",
            }
        )
    )

    payload = manager.runtime.calls[-1][1]
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert payload["messages"][0]["role"] == "system"
    assert "<tools>" in payload["messages"][0]["content"]
    assert "<function=FUNCTION_NAME>" in payload["messages"][0]["content"]
    assert payload["messages"][1] == {"role": "user", "content": "weather?"}
    message = response["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"][0]["type"] == "function"
    assert message["tool_calls"][0]["function"] == {
        "name": "get_weather",
        "arguments": '{"city":"Paris","units":"metric"}',
    }
    assert response["choices"][0]["finish_reason"] == "tool_calls"

    disabled = service.run_chat_completion(
        parse_chat_request(
            {
                "messages": [{"role": "user", "content": "just answer"}],
                "stream": False,
                "tools": tools,
                "tool_choice": "none",
            }
        )
    )
    disabled_payload = manager.runtime.calls[-1][1]
    assert disabled["choices"][0]["message"]["content"] == manager.runtime.chat_content
    assert disabled_payload["messages"] == [{"role": "user", "content": "just answer"}]
    assert "tools" not in disabled_payload
    assert "tool_choice" not in disabled_payload


def test_native_muse_tools_use_atem_prompt_and_convert_json_response(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True, native_tool_format="muse_glimmer")
    manager = FakeManager()
    manager.runtime.chat_content = (
        "<atem:function_calls><atem:invoke name=\"plan_set_todos\">"
        "<atem:parameter name=\"todos\">[{\"id\":\"draft-chapter\","
        "\"title\":\"Write a merchant story\",\"status\":\"in_progress\"}]"
        "</atem:parameter></atem:invoke></atem:function_calls>"
    )
    service = OpenAIService(config, paths, manager)
    tools = [{"type": "function", "function": {"name": "plan_set_todos", "parameters": {
        "type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object"}}},
    }}}]
    request = parse_chat_request({
        "messages": [{"role": "user", "content": "Find CALS."}],
        "stream": False,
        "tools": tools,
        "tool_choice": "auto",
    })

    response = service.run_chat_completion(request)

    payload = manager.runtime.calls[-1][1]
    assert "tools" not in payload and "tool_choice" not in payload
    assert "Muse Glimmer's ATEM protocol" in payload["messages"][0]["content"]
    assert payload["messages"][1] == {"role": "user", "content": "Find CALS."}
    assert response["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "plan_set_todos",
        "arguments": '{"todos":[{"id":"draft-chapter","title":"Write a merchant story","status":"in_progress"}]}',
    }
    assert response["choices"][0]["finish_reason"] == "tool_calls"


def test_native_llama_tools_preserve_prose_sse(tmp_path: Path) -> None:
    async def run() -> None:
        config, paths = make_config(tmp_path, native_tools=True)
        manager = FakeManager()
        manager.runtime.stream_contents = ["Qwen can explain literal XML like ", "<tool_call> without invoking a function."]
        service = OpenAIService(config, paths, manager)
        request = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "explain XML"}],
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            }
        )

        chunks = [chunk async for chunk in service.stream_chat_completion(request)]
        assert [chunk["choices"][0]["delta"].get("content") for chunk in chunks[:-1]] == manager.runtime.stream_contents
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    asyncio.run(run())


def test_native_qwen_parser_accepts_only_the_observed_complete_variation() -> None:
    tool_names = {"skill"}
    argument_names = {"skill": {"skill"}}
    calls = parse_native_tool_calls(
        "<tool_call>\nfunction=skill><parameter=skill>filament-resource-best-practices</parameter>"
        "</function></tool_call>",
        tool_names,
        argument_names,
    )

    assert calls is not None
    assert calls[0]["function"] == {
        "name": "skill",
        "arguments": '{"skill":"filament-resource-best-practices"}',
    }
    assert parse_native_tool_calls("Explain a literal <tool_call> tag.", tool_names, argument_names) is None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            "<tool_call><function=skill><parameter=skill>x</parameter></function>",
            "missing a closing tool-call tag",
        ),
        (
            "<tool_call><function=><parameter=skill>x</parameter></function></tool_call>",
            "missing or invalid function declaration",
        ),
        (
            "<tool_call><function=skill><parameter=skill>x</parameter></tool_call>",
            "missing a closing function tag",
        ),
        (
            "<tool_call><function=skill>text<parameter=skill>x</parameter></function></tool_call>",
            "unexpected text between parameter tags",
        ),
        (
            "<tool_call><function=skill><parameter=skill>x</function></tool_call>",
            "missing a closing parameter tag",
        ),
        (
            "<tool_call><function=skill><parameter=skill>x</parameter><parameter=skill>y</parameter></function></tool_call>",
            "repeats an argument key",
        ),
        (
            "<tool_call><function=skill><parameter=other>x</parameter></function></tool_call>",
            "undeclared argument key",
        ),
        (
            "<tool_call><function=other><parameter=skill>x</parameter></function></tool_call>",
            "selected an unknown tool",
        ),
    ],
)
def test_native_qwen_parser_reports_structural_errors_without_model_content(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_native_tool_calls(content, {"skill"}, {"skill": {"skill"}})


def test_native_qwen_missing_function_opener_converts_only_valid_calls(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True)
    manager = FakeManager()
    manager.runtime.chat_content = (
        "<tool_call>\nfunction=skill><parameter=skill>"
        "filament-resource-best-practices</parameter></function></tool_call>"
    )
    service = OpenAIService(config, paths, manager)
    tool = {
        "type": "function",
        "function": {
            "name": "skill",
            "parameters": {
                "type": "object",
                "properties": {"skill": {"type": "string"}},
            },
        },
    }

    response = service.run_chat_completion(
        parse_chat_request({"messages": [{"role": "user", "content": "use the skill"}], "tools": [tool]})
    )

    assert response["choices"][0]["message"]["content"] is None
    assert response["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "skill",
        "arguments": '{"skill":"filament-resource-best-practices"}',
    }

    manager.runtime.chat_content = "<tool_call>function=skill><parameter=other>x</parameter></function></tool_call>"
    with pytest.raises(ValueError, match="undeclared argument key"):
        service.run_chat_completion(
            parse_chat_request({"messages": [{"role": "user", "content": "use the skill"}], "tools": [tool]})
        )


def test_native_llama_tools_convert_sse_and_reject_malformed_calls(tmp_path: Path) -> None:
    async def run() -> None:
        config, paths = make_config(tmp_path, native_tools=True)
        manager = FakeManager()
        manager.runtime.stream_contents = [
            "<tool_call><function=lookup><parameter=query>",
            "CALS</parameter></function></tool_call>",
        ]
        service = OpenAIService(config, paths, manager)
        request = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "find CALS"}],
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                        },
                    }
                ],
            }
        )
        chunks = [chunk async for chunk in service.stream_chat_completion(request)]
        assert len(chunks) == 2
        call = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert call["function"] == {"name": "lookup", "arguments": '{"query":"CALS"}'}
        assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"
        assert "tools" not in manager.runtime.calls[-1][1]
        assert "tool_choice" not in manager.runtime.calls[-1][1]

        manager.runtime.stream_contents = [
            "<tool_call>\nfunction=lookup><parameter=query>",
            "CALS</parameter></function></tool_call>",
        ]
        chunks = [chunk async for chunk in service.stream_chat_completion(request)]
        assert len(chunks) == 2
        call = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
        assert call["function"] == {"name": "lookup", "arguments": '{"query":"CALS"}'}
        assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"

        manager.runtime.stream_contents = ["A literal <tool_call> tag example."]
        chunks = [chunk async for chunk in service.stream_chat_completion(request)]
        assert [chunk["choices"][0]["delta"].get("content") for chunk in chunks[:-1]] == manager.runtime.stream_contents
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        manager.runtime.chat_content = "<tool_call><function=lookup><parameter=query>CALS</function></tool_call>"
        malformed = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "find CALS"}],
                "stream": False,
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            }
        )
        with pytest.raises(ValueError, match="missing a closing parameter tag"):
            service.run_chat_completion(malformed)

        manager.runtime.stream_contents = [
            "<tool_call><function=lookup><parameter=query>CALS</parameter></function></tool_call>",
            " explanation",
        ]
        chunks = [chunk async for chunk in service.stream_chat_completion(request)]
        assert "content" not in chunks[0]["choices"][0]["delta"]
        assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "lookup"

    asyncio.run(run())




@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        (
            "/cals/v1/chat/completions",
            {"model": "target", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 33},
        ),
        (
            "/cals/v1/completions",
            {"model": "target", "prompt": "hello", "max_completion_tokens": 33},
        ),
    ],
)
def test_output_ceiling_rejects_openai_token_aliases_before_queue_admission(
    tmp_path: Path,
    endpoint: str,
    payload: dict[str, Any],
) -> None:
    async def run() -> None:
        config, paths = make_config(tmp_path, max_output_tokens=32)
        manager = FakeManager()
        service = OpenAIService(config, paths, manager)
        client = TestClient(TestServer(create_openai_app(service)))
        await client.start_server()
        try:
            response = await client.post(endpoint, json=payload)
            body = await response.json()
        finally:
            await client.close()

        assert response.status == 400
        assert body["error"]["type"] == "invalid_request_error"
        assert "max_tokens" in body["error"]["message"]
        assert manager.reservations == 0
        assert manager.preflight_aliases == []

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

def test_native_qwen_parser_extracts_interleaved_prose_and_multiple_calls() -> None:
    tool_names = {"lookup", "skill"}
    argument_names = {"lookup": {"query"}, "skill": {"skill"}}
    content = (
        "I will look this up. "
        "<tool_call><function=lookup><parameter=query>CALS</parameter></function></tool_call>"
        " Then I will apply the result. "
        "<tool_call>function=skill><parameter=skill>filament-resource-best-practices</parameter></function></tool_call>"
        " Done."
    )

    prose, calls = parse_native_tool_response(content, tool_names, argument_names)

    assert prose == "I will look this up.  Then I will apply the result.  Done."
    assert calls is not None
    assert [call["function"] for call in calls] == [
        {"name": "lookup", "arguments": '{"query":"CALS"}'},
        {"name": "skill", "arguments": '{"skill":"filament-resource-best-practices"}'},
    ]


def test_muse_glimmer_prompt_uses_atem_instructions() -> None:
    messages = native_tool_messages(
        [{"role": "user", "content": "Find CALS."}],
        [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "auto",
        "muse_glimmer",
    )

    assert "Muse Glimmer's ATEM protocol" in messages[0]["content"]
    assert "<atem:function_calls>" in messages[0]["content"]
    assert "Do not use <tool_call> tags" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "Find CALS."}


def test_muse_glimmer_atem_parses_only_tool_channel_calls() -> None:
    content = (
        "<|start|>assistant to=self<|message|>Reasoning mentions <atem:invoke name=\"lookup.lookup\">.<|eom|>"
        "<|start|>assistant to=lookup.*<|message|>"
        "<atem:function_calls><atem:invoke name=\"lookup.lookup\">"
        "<atem:parameter name=\"query\">  CALS  </atem:parameter>"
        "<atem:parameter name=\"limit\">3</atem:parameter>"
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=user<|message|>Done.<|eot|>"
    )

    prose, calls = parse_native_tool_response(content, {"lookup"}, {"lookup": {"query", "limit"}}, "muse_glimmer")

    assert prose == "Done."
    assert calls is not None
    assert calls[0]["function"] == {"name": "lookup", "arguments": '{"query":"  CALS  ","limit":3}'}


def test_muse_glimmer_parses_unframed_atem_calls() -> None:
    content = (
        "<atem:function_calls><atem:invoke name=\"read_skill.read_skill\">"
        "<atem:parameter name=\"skillId\">backman</atem:parameter>"
        "</atem:invoke></atem:function_calls>"
    )

    prose, calls = parse_native_tool_response(
        content,
        {"read_skill"},
        {"read_skill": {"skillId"}},
        "muse_glimmer",
    )

    assert prose == ""
    assert calls is not None
    assert calls[0]["function"] == {
        "name": "read_skill",
        "arguments": '{"skillId":"backman"}',
    }


def test_muse_glimmer_rejects_repeated_atem_invocations() -> None:
    invocation = (
        "<atem:function_calls><atem:invoke name=\"read_skill.read_skill\">"
        "<atem:parameter name=\"skillId\">backman</atem:parameter>"
        "</atem:invoke></atem:function_calls>"
    )
    with pytest.raises(ValueError, match="exactly one tool invocation"):
        parse_native_tool_response(
            invocation + invocation,
            {"read_skill"},
            {"read_skill": {"skillId"}},
            "muse_glimmer",
        )


def test_muse_glimmer_atem_transforms_json_response() -> None:
    content = (
        "<|start|>assistant to=lookup.*<|message|>"
        "<atem:function_calls><atem:invoke name=\"lookup.lookup\"><atem:parameter name=\"query\">CALS</atem:parameter>"
        "</atem:invoke></atem:function_calls><|eom|>"
    )
    response = transform_native_tool_response(
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]},
        {"lookup"},
        {"lookup": {"query"}},
        "muse_glimmer",
    )

    choice = response["choices"][0]
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"] == {
        "name": "lookup",
        "arguments": '{"query":"CALS"}',
    }
    assert choice["finish_reason"] == "tool_calls"


def test_muse_glimmer_atem_transforms_stream() -> None:
    content = (
        "<atem:function_calls><atem:invoke name=\"lookup.lookup\"><atem:parameter name=\"query\">CALS</atem:parameter>"
        "</atem:invoke></atem:function_calls>"
    )
    chunks = transform_native_tool_stream(
        iter([{"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}]),
        {"lookup"},
        {"lookup": {"query"}},
        "muse_glimmer",
    )
    result = list(chunks)

    assert result[0]["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    assert result[0]["choices"][0]["delta"]["tool_calls"][0]["function"] == {
        "name": "lookup",
        "arguments": '{"query":"CALS"}',
    }
    assert result[1]["choices"][0]["finish_reason"] == "tool_calls"


def test_native_qwen_response_preserves_prose_without_tool_calls() -> None:
    response = transform_native_tool_response(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "An ordinary answer."},
                    "finish_reason": "stop",
                }
            ]
        },
        {"lookup"},
        {"lookup": {"query"}},
    )

    choice = response["choices"][0]
    assert choice["message"]["content"] == "An ordinary answer."
    assert "tool_calls" not in choice["message"]
    assert choice["finish_reason"] == "stop"


def test_native_qwen_multiple_calls_hide_all_surrounding_prose() -> None:
    response = transform_native_tool_response(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "First. <tool_call><function=lookup><parameter=query>CALS</parameter></function></tool_call> "
                            "Second. <tool_call><function=skill><parameter=skill>impeccable</parameter></function></tool_call> Done."
                        ),
                    },
                    "finish_reason": "stop",
                }
            ]
        },
        {"lookup", "skill"},
        {"lookup": {"query"}, "skill": {"skill"}},
    )

    choice = response["choices"][0]
    assert choice["message"]["content"] is None
    assert [call["function"]["name"] for call in choice["message"]["tool_calls"]] == ["lookup", "skill"]
    assert choice["finish_reason"] == "tool_calls"


def test_native_qwen_response_hides_prose_with_tool_calls() -> None:
    response = transform_native_tool_response(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Checking now. <tool_call><function=lookup><parameter=query>CALS</parameter></function></tool_call> Results follow.",
                    },
                    "finish_reason": "stop",
                }
            ]
        },
        {"lookup"},
        {"lookup": {"query"}},
    )

    choice = response["choices"][0]
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"] == {"name": "lookup", "arguments": '{"query":"CALS"}'}
    assert choice["finish_reason"] == "tool_calls"


def test_native_qwen_stream_hides_interleaved_prose_with_tool_calls() -> None:
    chunks = list(
        transform_native_tool_stream(
            iter(
                [
                    {"id": "cmpl-test", "choices": [{"index": 0, "delta": {"content": "Prefix <tool_call><function=lookup>"}, "finish_reason": None}]},
                    {"id": "cmpl-test", "choices": [{"index": 0, "delta": {"content": "<parameter=query>CALS</parameter></function></tool_call> suffix"}, "finish_reason": None}]},
                    {"id": "cmpl-test", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            ),
            {"lookup"},
            {"lookup": {"query"}},
        )
    )

    assert len(chunks) == 2
    delta = chunks[0]["choices"][0]["delta"]
    assert delta["role"] == "assistant"
    assert "content" not in delta
    assert delta["tool_calls"][0]["function"] == {"name": "lookup", "arguments": '{"query":"CALS"}'}
    assert chunks[1]["choices"] == [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]


def test_native_qwen_mixed_prose_and_invalid_call_reports_structure() -> None:
    with pytest.raises(ValueError, match="missing a closing parameter tag"):
        parse_native_tool_response(
            "Before <tool_call><function=lookup><parameter=query>CALS</function></tool_call> after",
            {"lookup"},
            {"lookup": {"query"}},
        )


def test_reasoning_effort_and_chat_template_kwargs_are_forwarded(tmp_path: Path) -> None:
    service, manager = make_service(tmp_path)
    request = parse_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"preserve_thinking": False},
        }
    )

    service.run_chat_completion(request)
    _, payload = manager.runtime.calls[-1]
    assert payload["reasoning_effort"] == "low"
    assert payload["chat_template_kwargs"] == {"preserve_thinking": False}

    with pytest.raises(ValueError, match="reasoning_effort"):
        parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": ""})
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "bad"})


def test_rusting_strata_rejects_text_completions_before_queue_admission(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)
    strata_model = ModelConfig(
        runner="rusting_strata",
        file="target.gguf",
        chat_format=None,
        native_tools=False,
        runtime=config.models["target"].runtime,
        sampling=config.models["target"].sampling,
        speculative=config.models["target"].speculative,
        multimodal=config.models["target"].multimodal,
    )
    strata_cfg = CalsConfig(
        version=config.version,
        server=config.server,
        llama_server=config.llama_server,
        models={"target": strata_model},
        path=config.path,
    )
    manager = FakeManager()
    service = OpenAIService(strata_cfg, paths, manager)

    with pytest.raises(ValueError, match="Text completions"):
        service.preflight_alias("target", for_completions=True)
    assert manager.preflight_aliases == []