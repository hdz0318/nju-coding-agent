from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, cast

import httpx

from coding_agent.dsml import (
    DsmlParseError,
    contains_dsml_tool_calls,
    parse_dsml_tool_calls,
)
from coding_agent.models import AssistantTurn, Message, Role, ToolCall


class ProviderError(RuntimeError):
    """Raised when a model request or response cannot be used safely."""


class _RetryableResponseError(ProviderError):
    """Raised when a successful HTTP response is unsafe to accept."""


class Provider(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn: ...


def messages_to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    wire_messages: list[dict[str, Any]] = []
    for message in messages:
        wire: dict[str, Any] = {
            "role": message.role.value,
            "content": message.content,
        }
        if message.name is not None and message.role is not Role.TOOL:
            wire["name"] = message.name
        if message.role is Role.ASSISTANT and message.tool_calls:
            wire["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        if message.role is Role.TOOL:
            if not message.tool_call_id or not message.name:
                raise ProviderError("tool messages require both tool_call_id and name")
            wire["tool_call_id"] = message.tool_call_id
        wire_messages.append(wire)
    return wire_messages


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._max_retries = max(0, max_retries)
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout_seconds,
            transport=transport,
        )

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages_to_wire(messages),
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post("chat/completions", json=payload)
            except httpx.TransportError as error:
                if attempt >= self._max_retries:
                    raise ProviderError(
                        f"provider request failed after {attempt + 1} attempts: "
                        f"{type(error).__name__}"
                    ) from None
                self._backoff(attempt)
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt < self._max_retries:
                    self._backoff(attempt)
                    continue
                raise ProviderError(
                    f"provider returned retryable HTTP {response.status_code} "
                    f"after {attempt + 1} attempts"
                )
            if response.is_error:
                raise ProviderError(self._safe_http_error(response))

            try:
                raw_payload: object = response.json()
            except (json.JSONDecodeError, ValueError):
                raise ProviderError("provider response is not valid JSON") from None
            if not isinstance(raw_payload, dict):
                raise ProviderError("provider response must be a JSON object")
            try:
                return self._parse_response(cast(dict[str, Any], raw_payload))
            except _RetryableResponseError as error:
                if attempt >= self._max_retries:
                    raise ProviderError(
                        f"provider returned an invalid response after "
                        f"{attempt + 1} attempts: {error}"
                    ) from None
                self._backoff(attempt)
                continue

        raise ProviderError("provider retry loop terminated unexpectedly")

    def _backoff(self, attempt: int) -> None:
        self._sleep(0.5 * (2**attempt))

    def _safe_http_error(self, response: httpx.Response) -> str:
        prefix = f"provider returned HTTP {response.status_code}"
        try:
            payload: object = response.json()
        except (json.JSONDecodeError, ValueError):
            return prefix
        if not isinstance(payload, dict):
            return prefix
        data = cast(dict[str, object], payload)
        error_value = data.get("error")
        if not isinstance(error_value, dict):
            return prefix
        error = cast(dict[str, object], error_value)
        message = error.get("message")
        if not isinstance(message, str) or not message.strip():
            return prefix
        safe_message = message.replace(self._api_key, "[REDACTED]")[:500]
        return f"{prefix}: {safe_message}"

    def _parse_response(self, payload: Mapping[str, Any]) -> AssistantTurn:
        choices_value: object = payload.get("choices")
        if not isinstance(choices_value, list) or not choices_value:
            raise ProviderError("provider response has no choices")
        choices = cast(list[object], choices_value)
        choice_value = choices[0]
        if not isinstance(choice_value, dict):
            raise ProviderError("provider choice must be an object")
        choice = cast(dict[str, object], choice_value)
        message_value = choice.get("message")
        if not isinstance(message_value, dict):
            raise ProviderError("provider choice has no message object")
        message = cast(dict[str, object], message_value)

        content: object = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderError("assistant content must be text or null")

        raw_calls_value: object = message.get("tool_calls", [])
        if raw_calls_value is None:
            raw_calls_value = []
        if not isinstance(raw_calls_value, list):
            raise ProviderError("assistant tool_calls must be an array")
        raw_calls = cast(list[object], raw_calls_value)
        calls: list[ToolCall] = []
        if (
            not raw_calls
            and isinstance(content, str)
            and contains_dsml_tool_calls(content)
        ):
            try:
                content, dsml_calls = parse_dsml_tool_calls(content)
            except DsmlParseError as error:
                raise _RetryableResponseError(
                    f"invalid DSML tool-call markup: {error}"
                ) from None
            calls.extend(dsml_calls)
        else:
            for raw_call in raw_calls:
                calls.append(self._parse_tool_call(raw_call))
        call_ids = [call.id for call in calls]
        if len(call_ids) != len(set(call_ids)):
            raise ProviderError("assistant tool call IDs must be unique")
        if content is None and not calls:
            raise ProviderError(
                "assistant response contains neither text nor tool calls"
            )
        return AssistantTurn(content=content, tool_calls=tuple(calls))

    @staticmethod
    def _parse_tool_call(raw_call: object) -> ToolCall:
        if not isinstance(raw_call, dict):
            raise ProviderError("tool call must be an object")
        call = cast(dict[str, object], raw_call)
        call_id: object = call.get("id")
        call_type: object = call.get("type")
        function_value: object = call.get("function")
        if not isinstance(call_id, str) or not call_id:
            raise ProviderError("tool call id must be a non-empty string")
        if call_type != "function" or not isinstance(function_value, dict):
            raise ProviderError("only function tool calls are supported")
        function = cast(dict[str, object], function_value)
        name: object = function.get("name")
        arguments_json: object = function.get("arguments")
        if not isinstance(name, str) or not name:
            raise ProviderError("tool call name must be a non-empty string")
        if not isinstance(arguments_json, str):
            raise ProviderError("tool call arguments must be a JSON string")
        try:
            arguments: object = json.loads(arguments_json)
        except json.JSONDecodeError:
            raise ProviderError("tool call arguments are not valid JSON") from None
        if not isinstance(arguments, dict):
            raise ProviderError("tool call arguments must decode to an object")
        return ToolCall(call_id, name, cast(dict[str, Any], arguments))

    def close(self) -> None:
        self._client.close()
