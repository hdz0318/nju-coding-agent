from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from coding_agent.models import ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class ToolContext:
    workspace: Path
    approval_mode: str
    approve: Callable[[str], bool]
    command_timeout: int


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], ToolResult]


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(False, error=f"unknown tool: {call.name}")
        error = _validate_arguments(call.arguments, tool.parameters)
        if error is not None:
            return ToolResult(False, error=error)
        try:
            return tool.handler(call.arguments, context)
        except Exception as exc:
            return ToolResult(False, error=f"{type(exc).__name__}: {exc}")


def _validate_arguments(
    arguments: dict[str, Any], schema: dict[str, Any]
) -> str | None:
    required_value: object = schema.get("required", [])
    if isinstance(required_value, list):
        required = cast(list[object], required_value)
        for name in required:
            if isinstance(name, str) and name not in arguments:
                return f"missing required argument: {name}"

    properties_value: object = schema.get("properties", {})
    if not isinstance(properties_value, dict):
        return "tool schema has invalid properties"
    properties = cast(dict[str, object], properties_value)
    if schema.get("additionalProperties") is False:
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            return f"unknown argument: {unknown[0]}"

    expected_types: dict[str, type[object]] = {
        "string": str,
        "integer": int,
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    for name, value in arguments.items():
        definition_value = properties.get(name)
        if not isinstance(definition_value, dict):
            continue
        definition = cast(dict[str, object], definition_value)
        expected_name = definition.get("type")
        expected = (
            expected_types.get(expected_name)
            if isinstance(expected_name, str)
            else None
        )
        if expected is int and isinstance(value, bool):
            return f"argument {name} must be integer"
        if expected is not None and not isinstance(value, expected):
            return f"argument {name} must be {expected_name}"
        minimum: object = definition.get("minimum")
        maximum: object = definition.get("maximum")
        if isinstance(value, int) and isinstance(minimum, int) and value < minimum:
            return f"argument {name} must be at least {minimum}"
        if isinstance(value, int) and isinstance(maximum, int) and value > maximum:
            return f"argument {name} must be at most {maximum}"
    return None
