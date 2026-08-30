from __future__ import annotations

import json
import re
import uuid
from typing import NoReturn

from coding_agent.models import ToolCall

_FULLWIDTH_BAR = "\N{FULLWIDTH VERTICAL LINE}"
_TOOL_CALLS_OPEN = "<|DSML|tool_calls>"
_TOOL_CALLS_CLOSE = "</|DSML|tool_calls>"
_INVOKE_CLOSE = "</|DSML|invoke>"
_PARAMETER_CLOSE = "</|DSML|parameter>"
_INVOKE_OPEN = re.compile(r'<\|DSML\|invoke name="([^"<>\s]+)">')
_PARAMETER_OPEN = re.compile(
    r'<\|DSML\|parameter name="([^"<>\s]+)" string="(true|false)">'
)


class DsmlParseError(ValueError):
    """Raised when DeepSeek DSML tool-call text is incomplete or ambiguous."""


def contains_dsml_tool_calls(content: str) -> bool:
    return _TOOL_CALLS_OPEN in _normalize_markers(content)


def parse_dsml_tool_calls(content: str) -> tuple[str | None, tuple[ToolCall, ...]]:
    normalized = _normalize_markers(content)
    if normalized.count(_TOOL_CALLS_OPEN) != 1:
        raise DsmlParseError("expected exactly one tool_calls opening tag")
    if normalized.count(_TOOL_CALLS_CLOSE) != 1:
        raise DsmlParseError("expected exactly one tool_calls closing tag")

    start = normalized.index(_TOOL_CALLS_OPEN)
    body_start = start + len(_TOOL_CALLS_OPEN)
    end = normalized.find(_TOOL_CALLS_CLOSE, body_start)
    if end < 0:
        raise DsmlParseError("tool_calls tags are out of order")
    block_end = end + len(_TOOL_CALLS_CLOSE)
    prefix = normalized[:start]
    suffix = normalized[block_end:]
    if "<|DSML|" in prefix or "</|DSML|" in prefix:
        raise DsmlParseError("unexpected DSML markup before tool_calls block")
    if suffix.strip():
        raise DsmlParseError("unexpected text after tool_calls block")

    calls = _parse_invocations(normalized[body_start:end])
    if not calls:
        raise DsmlParseError("tool_calls block must contain at least one invocation")
    remaining_content = content[:start].strip() or None
    return remaining_content, tuple(calls)


def _normalize_markers(content: str) -> str:
    return content.replace(f"<{_FULLWIDTH_BAR}DSML{_FULLWIDTH_BAR}", "<|DSML|").replace(
        f"</{_FULLWIDTH_BAR}DSML{_FULLWIDTH_BAR}", "</|DSML|"
    )


def _parse_invocations(body: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    position = 0
    while position < len(body):
        position = _skip_whitespace(body, position)
        if position == len(body):
            break
        match = _INVOKE_OPEN.match(body, position)
        if match is None:
            raise DsmlParseError("unexpected content inside tool_calls block")
        name = match.group(1)
        invoke_end = body.find(_INVOKE_CLOSE, match.end())
        if invoke_end < 0:
            raise DsmlParseError("invocation is missing its closing tag")
        arguments = _parse_parameters(body[match.end() : invoke_end])
        calls.append(ToolCall(f"call_dsml_{uuid.uuid4().hex}", name, arguments))
        position = invoke_end + len(_INVOKE_CLOSE)
    return calls


def _parse_parameters(body: str) -> dict[str, object]:
    arguments: dict[str, object] = {}
    position = 0
    while position < len(body):
        position = _skip_whitespace(body, position)
        if position == len(body):
            break
        match = _PARAMETER_OPEN.match(body, position)
        if match is None:
            raise DsmlParseError("unexpected content inside invocation")
        name, is_string = match.groups()
        if name in arguments:
            raise DsmlParseError(f"duplicate parameter: {name}")
        parameter_end = body.find(_PARAMETER_CLOSE, match.end())
        if parameter_end < 0:
            raise DsmlParseError(f"parameter {name} is missing its closing tag")
        raw_value = body[match.end() : parameter_end]
        if is_string == "true":
            value: object = raw_value
        else:
            try:
                value = json.loads(raw_value, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError):
                raise DsmlParseError(
                    f"non-string parameter {name} must contain valid JSON"
                ) from None
        arguments[name] = value
        position = parameter_end + len(_PARAMETER_CLOSE)
    return arguments


def _skip_whitespace(value: str, position: int) -> int:
    while position < len(value) and value[position].isspace():
        position += 1
    return position


def _reject_json_constant(_value: str) -> NoReturn:
    raise ValueError("non-finite JSON number")
