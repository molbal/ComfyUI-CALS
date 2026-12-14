from __future__ import annotations

import html
import json
import re
import uuid
from typing import Any, Iterator, Mapping, Sequence

_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_NATIVE_TOOL_CALL_START_RE = re.compile(r"<tool_call>\s*(?:<function=|function=)")
_FUNCTION_RE = re.compile(r"<function=([A-Za-z0-9_.-]+)>(.*?)</function>", re.DOTALL)
_QWEN_FUNCTION_RE = re.compile(r"function=([A-Za-z0-9_.-]+)>(.*?)</function>", re.DOTALL)
_PARAMETER_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>", re.DOTALL)
_FUNCTION_DECLARATION_RE = re.compile(r"(?:<function=|function=)")
_PARAMETER_DECLARATION_RE = re.compile(r"<parameter=")
_ATEM_MESSAGE_RE = re.compile(r"<\|start\|>assistant(?:\s+to=([^\s<]+))?<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>)", re.DOTALL)
_ATEM_PREFIX_MESSAGE_RE = re.compile(r"^\s*(?:to=([^\s<]+))?<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>)", re.DOTALL)
_ATEM_TOOL_CALLS_RE = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", re.DOTALL)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([A-Za-z0-9_.-]+)">(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAMETER_RE = re.compile(r'<atem:parameter\s+name="([A-Za-z0-9_.-]+)">(.*?)</atem:parameter>', re.DOTALL)


def native_tool_instructions(tools: Sequence[dict[str, Any]], tool_choice: str | dict[str, Any] | None, tool_format: str = "qwen") -> str:
    catalog = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"))
    if tool_choice == "required":
        choice = "You must call at least one available function."
    elif isinstance(tool_choice, dict):
        choice = f"You must call only the function {tool_choice['function']['name']}."
    else:
        choice = "Call a function only when it is needed."
    if tool_format == "muse_glimmer":
        namespaces = list(dict.fromkeys(tool["function"]["name"].split(".", 1)[0] for tool in tools))
        recipients = ["\"self\"", *(f"\"{namespace}.*\"" for namespace in namespaces), "\"user\""]
        return (
            "## Available tools\n" f"{choice}\n"
            "Tool definitions (JSON):\n" f"{catalog}\n"
            "Valid recipients: " + ", ".join(recipients) + ".\n"
            "Use Muse Glimmer's ATEM protocol for tool calls. Address the assistant message to the listed namespace wildcard (for example, to=lookup.*), and use the exact function name from the catalog in invoke name. Emit this body: "
            "<atem:function_calls><atem:invoke name=\"NAME\"><atem:parameter name=\"ARGUMENT\">VALUE</atem:parameter></atem:invoke></atem:function_calls>. "
            "Use one parameter per argument; write strings as text and lists, objects, booleans, numbers, and null as JSON. "
            "Emit exactly one invoke per response, then wait for its result before making another call. "
            "Do not use <tool_call> tags or markdown fences."
        )
    return (
        "## Tools\n" f"{choice}\n" "Available functions are provided as JSON:\n" f"<tools>{catalog}</tools>\n"
        "When calling a function, emit only this exact Qwen XML form (one or more calls are allowed):\n"
        "<tool_call><function=FUNCTION_NAME><parameter=PARAMETER_NAME>VALUE</parameter></function></tool_call>\n"
        "The opening '<' before function= is required: never write <tool_call>function=FUNCTION_NAME>.\n"
        "Use one parameter element per argument. VALUE must be valid JSON when it is not a string; "
        "string values may be written directly. Do not use markdown fences or OpenAI tools fields."
    )


def native_tool_messages(messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]], tool_choice: str | dict[str, Any] | None, tool_format: str = "qwen") -> list[dict[str, Any]]:
    return [{"role": "system", "content": native_tool_instructions(tools, tool_choice, tool_format)}, *[dict(message) for message in messages]]


def _argument_value(value: str) -> Any:
    value = html.unescape(value).strip()
    if not value:
        return ""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parse_call(call: re.Match[str], tool_names: set[str], tool_argument_names: Mapping[str, set[str]] | None) -> dict[str, Any]:
    body = call.group(1).strip()
    function = _FUNCTION_RE.fullmatch(body) or _QWEN_FUNCTION_RE.fullmatch(body)
    if function is None:
        if _FUNCTION_DECLARATION_RE.search(body) and "</function>" not in body:
            raise ValueError("CALS native Qwen tool call is missing a closing function tag.")
        raise ValueError("CALS native Qwen tool call has a missing or invalid function declaration.")
    name, parameters = function.groups()
    if name not in tool_names:
        raise ValueError("CALS native Qwen tool call selected an unknown tool.")
    arguments: dict[str, Any] = {}
    offset = 0
    for parameter in _PARAMETER_RE.finditer(parameters):
        if parameters[offset:parameter.start()].strip():
            raise ValueError("CALS native Qwen tool call has unexpected text between parameter tags.")
        key, value = parameter.groups()
        if key in arguments:
            raise ValueError("CALS native Qwen tool call repeats an argument key.")
        if tool_argument_names is not None and key not in tool_argument_names.get(name, set()):
            raise ValueError("CALS native Qwen tool call has an undeclared argument key.")
        arguments[key] = _argument_value(value)
        offset = parameter.end()
    if parameters[offset:].strip():
        remainder = parameters[offset:]
        if _PARAMETER_DECLARATION_RE.search(remainder) and "</parameter>" not in remainder:
            raise ValueError("CALS native Qwen tool call is missing a closing parameter tag.")
        raise ValueError("CALS native Qwen tool call has a missing or invalid parameter tag.")
    return {"id": f"call_{uuid.uuid4().hex}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))}}


def _atem_argument_value(value: str) -> Any:
    stripped = value.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return value
    return value if isinstance(parsed, str) and not stripped.startswith('"') else parsed


def _parse_atem_tool_response(
    content: str,
    tool_names: set[str],
    tool_argument_names: Mapping[str, set[str]] | None,
) -> tuple[str, list[dict[str, Any]] | None]:
    prefix = _ATEM_PREFIX_MESSAGE_RE.match(content)
    start = prefix.end() if prefix is not None else 0
    messages = [(match.group(1), match.group(2)) for match in _ATEM_MESSAGE_RE.finditer(content, start)]
    if prefix is not None:
        messages.insert(0, (prefix.group(1), prefix.group(2)))
    if messages:
        tool_bodies = [
            (body, recipient)
            for recipient, body in messages
            if recipient not in {None, "user", "self"}
        ]
        final_content = "".join(
            body for recipient, body in messages if recipient in {None, "user"}
        )
        bodies = [body for body, _ in tool_bodies]
    else:
        if "<|start|>assistant" in content and ("<atem:function_calls" in content or "<atem:invoke" in content):
            raise ValueError("CALS native Muse Glimmer tool call is missing complete channel framing.")
        if "<atem:function_calls" in content:
            tool_bodies = [(content, None)]
            bodies = [content]
            final_content = ""
        elif "<atem:invoke" in content:
            raise ValueError("CALS native Muse Glimmer tool call is missing a function_calls block.")
        else:
            tool_bodies = []
            bodies = []
            final_content = content

    calls: list[dict[str, Any]] = []
    for body, recipient in tool_bodies:
        blocks = list(_ATEM_TOOL_CALLS_RE.finditer(body))
        if "<atem:function_calls" in body and not blocks:
            raise ValueError("CALS native Muse Glimmer tool call is missing a closing function_calls tag.")
        if not blocks:
            continue
        for block in blocks:
            inner = block.group(1)
            offset = 0
            invocations = list(_ATEM_INVOKE_RE.finditer(inner))
            if not invocations:
                raise ValueError("CALS native Muse Glimmer tool call has a missing or invalid invoke declaration.")
            for invocation in invocations:
                if inner[offset:invocation.start()].strip():
                    raise ValueError("CALS native Muse Glimmer tool call has unexpected text between invoke tags.")
                emitted_name, parameter_text = invocation.groups()
                if recipient is not None and recipient != emitted_name and not (
                    recipient.endswith(".*")
                    and (
                        emitted_name == recipient[:-2]
                        or emitted_name.startswith(recipient[:-1])
                    )
                ):
                    raise ValueError("CALS native Muse Glimmer tool recipient does not match its invoke name.")
                name = emitted_name
                if name not in tool_names:
                    head, separator, tail = name.partition(".")
                    if separator and head == tail and head in tool_names:
                        name = head
                    else:
                        raise ValueError("CALS native Muse Glimmer tool call selected an unknown tool.")
                arguments: dict[str, Any] = {}
                pos = 0
                for parameter in _ATEM_PARAMETER_RE.finditer(parameter_text):
                    if parameter_text[pos:parameter.start()].strip():
                        raise ValueError("CALS native Muse Glimmer tool call has unexpected text between parameters.")
                    key, value = parameter.groups()
                    if key in arguments:
                        raise ValueError("CALS native Muse Glimmer tool call repeats an argument key.")
                    if tool_argument_names is not None and key not in tool_argument_names.get(name, set()):
                        raise ValueError("CALS native Muse Glimmer tool call has an undeclared argument key.")
                    arguments[key] = _atem_argument_value(value)
                    pos = parameter.end()
                if parameter_text[pos:].strip():
                    raise ValueError("CALS native Muse Glimmer tool call has a missing or invalid parameter tag.")
                calls.append({
                    "id": f"call_{uuid.uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
                    },
                })
                offset = invocation.end()
            if inner[offset:].strip():
                raise ValueError("CALS native Muse Glimmer tool call has unexpected text after an invoke.")
    if not calls and any("<atem:function_calls" in body or "<atem:invoke" in body for body in bodies):
        raise ValueError("CALS native Muse Glimmer tool call has a missing or invalid function_calls block.")
    if len(calls) > 1:
        raise ValueError("CALS native Muse Glimmer response must contain exactly one tool invocation.")
    return final_content, calls or None


def parse_native_tool_response(content: str, tool_names: set[str], tool_argument_names: Mapping[str, set[str]] | None = None, tool_format: str = "qwen") -> tuple[str, list[dict[str, Any]] | None]:
    if tool_format == "muse_glimmer":
        return _parse_atem_tool_response(content, tool_names, tool_argument_names)
    calls = list(_CALL_RE.finditer(content))
    candidate_calls = [call for call in calls if _NATIVE_TOOL_CALL_START_RE.search(call.group(0))]
    starts = list(_NATIVE_TOOL_CALL_START_RE.finditer(content))
    if not candidate_calls:
        if starts:
            raise ValueError("CALS native Qwen tool call is missing a closing tool-call tag.")
        return content, None
    if any(not any(call.start() <= start.start() < call.end() for call in candidate_calls) for start in starts):
        raise ValueError("CALS native Qwen tool call is missing a closing tool-call tag.")
    parsed = [_parse_call(call, tool_names, tool_argument_names) for call in candidate_calls]
    prose: list[str] = []
    cursor = 0
    for call in candidate_calls:
        prose.append(content[cursor:call.start()])
        cursor = call.end()
    prose.append(content[cursor:])
    return "".join(prose), parsed


def parse_native_tool_calls(content: str, tool_names: set[str], tool_argument_names: Mapping[str, set[str]] | None = None, tool_format: str = "qwen") -> list[dict[str, Any]] | None:
    _, calls = parse_native_tool_response(content, tool_names, tool_argument_names, tool_format)
    return calls


def transform_native_tool_response(response: Mapping[str, Any], tool_names: set[str], tool_argument_names: Mapping[str, set[str]] | None = None, tool_format: str = "qwen") -> dict[str, Any]:
    transformed = dict(response)
    choices = response.get("choices")
    if not isinstance(choices, list):
        raise ValueError("Malformed upstream chat completion response: choices must be a list.")
    transformed_choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            raise ValueError("Malformed upstream chat completion response choice.")
        converted = dict(choice)
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Malformed upstream chat completion response message.")
        content = message.get("content")
        if not isinstance(content, str):
            transformed_choices.append(converted)
            continue
        prose, calls = parse_native_tool_response(content, tool_names, tool_argument_names, tool_format)
        if calls is not None:
            converted["message"] = {**message, "content": None, "tool_calls": calls}
            converted["finish_reason"] = "tool_calls"
        elif tool_format == "muse_glimmer" and prose != content:
            converted["message"] = {**message, "content": prose or None}
        transformed_choices.append(converted)
    transformed["choices"] = transformed_choices
    return transformed


def transform_native_tool_stream(chunks: Iterator[dict[str, Any]], tool_names: set[str], tool_argument_names: Mapping[str, set[str]] | None = None, tool_format: str = "qwen") -> Iterator[dict[str, Any]]:
    buffered = list(chunks)
    contents: dict[int, str] = {}
    finish_reasons: dict[int, Any] = {}
    for chunk in buffered:
        for choice in chunk.get("choices", []):
            index = choice.get("index", 0)
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content is not None:
                if not isinstance(content, str):
                    raise ValueError("Malformed upstream chat completion stream content.")
                contents[index] = contents.get(index, "") + content
            if choice.get("finish_reason") is not None:
                finish_reasons[index] = choice["finish_reason"]
    parsed = {index: parse_native_tool_response(content, tool_names, tool_argument_names, tool_format) for index, content in contents.items()}
    if tool_format == "muse_glimmer":
        template = dict(buffered[-1]) if buffered else {}
        first = {key: value for key, value in template.items() if key != "choices"}
        first["choices"] = []
        final = {key: value for key, value in template.items() if key != "choices"}
        final["choices"] = []
        for index, (prose, calls) in parsed.items():
            delta: dict[str, Any] = {"role": "assistant"}
            if calls is not None:
                delta["tool_calls"] = [
                    {**call, "index": call_index}
                    for call_index, call in enumerate(calls)
                ]
            elif prose:
                delta["content"] = prose
            first["choices"].append({"index": index, "delta": delta, "finish_reason": None})
            final["choices"].append({
                "index": index,
                "delta": {},
                "finish_reason": "tool_calls" if calls is not None else finish_reasons.get(index, "stop"),
            })
        yield first
        yield final
        return
    if not any(calls is not None for _, calls in parsed.values()):
        yield from buffered
        return
    template = dict(buffered[-1]) if buffered else {}
    first = {key: value for key, value in template.items() if key != "choices"}
    first_choices = []
    for index, (_, calls) in parsed.items():
        delta: dict[str, Any] = {"role": "assistant"}
        if calls is not None:
            delta["tool_calls"] = [
                {**call, "index": call_index}
                for call_index, call in enumerate(calls)
            ]
        first_choices.append({"index": index, "delta": delta, "finish_reason": None})
    first["choices"] = first_choices
    yield first
    final = {key: value for key, value in template.items() if key != "choices"}
    final["choices"] = [{"index": index, "delta": {}, "finish_reason": "tool_calls" if calls is not None else finish_reasons.get(index, "stop")} for index, (_, calls) in parsed.items()]
    yield final