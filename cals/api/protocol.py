from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


_SAMPLING_FIELDS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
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
            "Field 'repeat_last_n' is configuration-only because llama-cpp-python "
            "does not expose a per-request repeat window."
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
    if "stop" in sampling:
        stop = sampling["stop"]
        if isinstance(stop, str):
            sampling["stop"] = [stop]
        elif not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
            raise ValueError("Field 'stop' must be a string or list of strings.")
    return sampling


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
    return ChatCompletionRequest(
        messages=normalized,
        model=_model(payload),
        stream=bool(payload.get("stream", False)),
        sampling=_sampling(payload),
        tools=tools,
        tool_choice=tool_choice,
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
        stream=bool(payload.get("stream", False)),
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
