from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


MAX_ACTIVE_TOOLS = 32
MAX_TOOL_SCHEMA_BYTES = 12 * 1024
MAX_TOOL_SCHEMA_DEPTH = 8
MAX_TOOL_SCHEMA_VALUES = 96
MAX_TOOL_CONTAINER_ITEMS = 32
MAX_TOOL_STRING_BYTES = 1024
MAX_TOOL_REPETITIONS = 16

_SAMPLING_FIELDS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "seed",
    "stop",
}


@dataclass(frozen=True)
class ChatCompletionRequest:
    messages: list[dict[str, Any]]
    model: str | None
    stream: bool
    sampling: dict[str, Any]
    tools: list[dict[str, Any]] | None
    tool_choice: str | dict[str, Any] | None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None


@dataclass(frozen=True)
class CompletionRequest:
    prompt: str | list[int]
    model: str | None
    stream: bool
    sampling: dict[str, Any]


def _model(payload: dict[str, Any]) -> str | None:
    value = payload.get("model")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("Field 'model' must be a non-empty CALS model alias.")
    return value


def _sampling(payload: dict[str, Any]) -> dict[str, Any]:
    sampling = {key: payload[key] for key in _SAMPLING_FIELDS if payload.get(key) is not None}
    repetition_penalty = payload.get("repetition_penalty")
    repeat_penalty = payload.get("repeat_penalty")
    if repetition_penalty is not None:
        if repeat_penalty is not None and repetition_penalty != repeat_penalty:
            raise ValueError("Fields 'repeat_penalty' and 'repetition_penalty' cannot disagree.")
        sampling["repeat_penalty"] = repetition_penalty
    if payload.get("repeat_last_n") is not None:
        raise ValueError(
            "Field 'repeat_last_n' is configuration-only; CALS forwards its YAML "
            "default to the managed llama-server."
        )
    if payload.get("max_tokens") is not None:
        sampling["max_tokens"] = payload["max_tokens"]
    elif payload.get("max_completion_tokens") is not None:
        sampling["max_tokens"] = payload["max_completion_tokens"]

    if "max_tokens" in sampling:
        max_tokens = sampling["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("Field 'max_tokens' must be a positive integer.")
    for name in ("temperature", "top_p", "min_p", "typical_p", "repeat_penalty", "presence_penalty", "frequency_penalty"):
        if name not in sampling:
            continue
        value = sampling[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Field {name!r} must be a number.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Field {name!r} must be finite.")
        sampling[name] = value
    if "temperature" in sampling and sampling["temperature"] < 0:
        raise ValueError("Field 'temperature' must be at least 0.")
    for name in ("top_p", "min_p", "typical_p"):
        if name in sampling and not 0 <= sampling[name] <= 1:
            raise ValueError(f"Field {name!r} must be between 0 and 1.")
    if "repeat_penalty" in sampling and sampling["repeat_penalty"] <= 0:
        raise ValueError("Field 'repeat_penalty' must be greater than 0.")
    for name in ("presence_penalty", "frequency_penalty"):
        if name in sampling and not -2 <= sampling[name] <= 2:
            raise ValueError(f"Field {name!r} must be between -2 and 2.")
    if "top_k" in sampling:
        top_k = sampling["top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("Field 'top_k' must be a non-negative integer.")
    if "seed" in sampling and sampling["seed"] is not None:
        seed = sampling["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Field 'seed' must be an integer or null.")
    if "logit_bias" in sampling:
        logit_bias = sampling["logit_bias"]
        if not isinstance(logit_bias, dict):
            raise ValueError("Field 'logit_bias' must be an object.")
        for token, bias in logit_bias.items():
            if not isinstance(token, str) or not token:
                raise ValueError("Field 'logit_bias' token IDs must be non-empty strings.")
            if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(bias):
                raise ValueError("Field 'logit_bias' values must be finite numbers.")
    if "stop" in sampling:
        stop = sampling["stop"]
        if isinstance(stop, str):
            sampling["stop"] = [stop]
        elif not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
            raise ValueError("Field 'stop' must be a string or list of strings.")
    return sampling


def _tool_limit_error(detail: str) -> ValueError:
    return ValueError(
        f"Field 'tools' {detail}. Send a smaller selected tool subset / simplified schemas."
    )


def _validate_tool_schema(value: Any, depth: int = 0, values: list[int] | None = None) -> None:
    if depth > MAX_TOOL_SCHEMA_DEPTH:
        raise _tool_limit_error(f"exceeds the maximum nesting depth of {MAX_TOOL_SCHEMA_DEPTH}")
    if values is None:
        values = [0]
    values[0] += 1
    if values[0] > MAX_TOOL_SCHEMA_VALUES:
        raise _tool_limit_error(f"exceeds {MAX_TOOL_SCHEMA_VALUES} schema values")

    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_TOOL_STRING_BYTES:
            raise _tool_limit_error(
                f"contains a string longer than {MAX_TOOL_STRING_BYTES} UTF-8 bytes"
            )
        return
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, list):
        if len(value) > MAX_TOOL_CONTAINER_ITEMS:
            raise _tool_limit_error(
                f"contains a container with more than {MAX_TOOL_CONTAINER_ITEMS} values"
            )
        for item in value:
            _validate_tool_schema(item, depth + 1, values)
        return
    if isinstance(value, dict):
        if len(value) > MAX_TOOL_CONTAINER_ITEMS:
            raise _tool_limit_error(
                f"contains a container with more than {MAX_TOOL_CONTAINER_ITEMS} values"
            )
        for key, item in value.items():
            if len(key.encode("utf-8")) > MAX_TOOL_STRING_BYTES:
                raise _tool_limit_error(
                    f"contains a string longer than {MAX_TOOL_STRING_BYTES} UTF-8 bytes"
                )
            _validate_tool_schema(item, depth + 1, values)
        return
    raise ValueError("Field 'tools' JSON schema values must be JSON values.")


def _validate_schema_repetitions(schema: dict[str, Any]) -> None:
    for key in ("minItems", "maxItems", "minLength", "maxLength"):
        value = schema.get(key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Field 'tools' JSON schema {key!r} must be a non-negative integer.")
            if value > MAX_TOOL_REPETITIONS:
                raise _tool_limit_error(
                    f"uses {key} above the maximum of {MAX_TOOL_REPETITIONS}"
                )
    for value in schema.values():
        if isinstance(value, dict):
            _validate_schema_repetitions(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _validate_schema_repetitions(item)


def validate_active_tool_limits(tools: list[dict[str, Any]] | None, runner: str) -> None:
    if tools is None or runner != "llama_server":
        return
    if len(tools) > MAX_ACTIVE_TOOLS:
        raise _tool_limit_error(f"contains more than {MAX_ACTIVE_TOOLS} active functions")
    schema_bytes = 0
    for tool in tools:
        function = tool["function"]
        for value in (function["name"], function.get("description")):
            if value is not None and len(value.encode("utf-8")) > MAX_TOOL_STRING_BYTES:
                raise _tool_limit_error(
                    f"contains a string longer than {MAX_TOOL_STRING_BYTES} UTF-8 bytes"
                )
        schema = function["parameters"]
        encoded_schema = json.dumps(
            schema,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        schema_bytes += len(encoded_schema)
        if schema_bytes > MAX_TOOL_SCHEMA_BYTES:
            raise _tool_limit_error(
                f"schemas exceed {MAX_TOOL_SCHEMA_BYTES} UTF-8 bytes in total"
            )
        _validate_tool_schema(schema)
        _validate_schema_repetitions(schema)


def _tools(payload: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | dict[str, Any] | None]:
    tools = payload.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("Field 'tools' must be a list.")
        normalized_tools = []
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError(f"Field 'tools[{index}]' must be a function tool.")
            function = tool.get("function")
            if not isinstance(function, dict):
                raise ValueError(f"Field 'tools[{index}].function' must be an object.")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field 'tools[{index}].function.name' must be a non-empty string.")
            description = function.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(f"Field 'tools[{index}].function.description' must be a string.")
            parameters = function.get("parameters")
            if not isinstance(parameters, dict):
                raise ValueError(f"Field 'tools[{index}].function.parameters' must be a JSON schema object.")
            normalized_tools.append(dict(tool))
        tools = normalized_tools

    tool_choice = payload.get("tool_choice")
    if tool_choice is not None:
        if isinstance(tool_choice, str):
            if tool_choice not in {"none", "auto", "required"}:
                raise ValueError("Field 'tool_choice' must be 'none', 'auto', 'required', or a named function.")
            if tool_choice != "none" and not tools:
                raise ValueError(f"Field 'tool_choice' cannot be {tool_choice!r} without at least one tool.")
        elif isinstance(tool_choice, dict):
            function = tool_choice.get("function")
            if (
                tool_choice.get("type") != "function"
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"]
            ):
                raise ValueError("Named field 'tool_choice' must identify a non-empty function name.")
            if tools is None or not any(
                tool["function"]["name"] == function["name"] for tool in tools
            ):
                raise ValueError(f"Tool choice {function['name']!r} is not present in 'tools'.")
            tool_choice = dict(tool_choice)
        else:
            raise ValueError("Field 'tool_choice' must be a string or object.")
    if tool_choice == "none":
        return None, None
    return tools, tool_choice


def parse_chat_request(payload: dict[str, Any]) -> ChatCompletionRequest:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Field 'messages' must be a non-empty list.")
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each item in 'messages' must be an object.")
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("Each message must have a non-empty string 'role'.")
        normalized.append(dict(message))
    tools, tool_choice = _tools(payload)
    reasoning_effort = payload.get("reasoning_effort")
    if reasoning_effort is not None:
        if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
            raise ValueError("Field 'reasoning_effort' must be a non-empty string.")
        reasoning_effort = reasoning_effort.strip()
    chat_template_kwargs = payload.get("chat_template_kwargs")
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("Field 'chat_template_kwargs' must be an object.")
        chat_template_kwargs = dict(chat_template_kwargs)
    return ChatCompletionRequest(
        messages=normalized,
        model=_model(payload),
        stream=bool(payload.get("stream", True)),
        sampling=_sampling(payload),
        tools=tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
        chat_template_kwargs=chat_template_kwargs,
    )


def parse_completion_request(payload: dict[str, Any]) -> CompletionRequest:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) and not (
        isinstance(prompt, list)
        and all(isinstance(token, int) and not isinstance(token, bool) for token in prompt)
    ):
        raise ValueError("Field 'prompt' must be a string or list of token IDs.")
    return CompletionRequest(
        prompt=prompt,
        model=_model(payload),
        stream=bool(payload.get("stream", True)),
        sampling=_sampling(payload),
    )


def create_error_response(
    message: str,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"message": str(message), "type": error_type}
    if code is not None:
        error["code"] = code
    if param is not None:
        error["param"] = param
    return {"error": error}
