from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from coding_agent.models import Message, Role, ToolCall
from coding_agent.provider import (
    OpenAICompatibleProvider,
    ProviderError,
    messages_to_wire,
)


def make_provider(
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    *,
    max_retries: int = 0,
) -> OpenAICompatibleProvider:
    transport = httpx.MockTransport(
        handler or (lambda _request: httpx.Response(200, json={"choices": []}))
    )
    return OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        api_key="top-secret",
        model="test-model",
        max_retries=max_retries,
        transport=transport,
        sleep=lambda _seconds: None,
    )


def test_messages_to_wire_preserves_tool_protocol() -> None:
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("call-1", "read_file", {"path": "a.py"}),),
        ),
        Message(
            Role.TOOL,
            '{"ok":true}',
            tool_call_id="call-1",
            name="read_file",
        ),
    ]

    wire = messages_to_wire(messages)

    assert wire == [
        {"role": "system", "content": "rules"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path":"a.py"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"ok":true}',
            "tool_call_id": "call-1",
        },
    ]


def test_parse_plain_text_completion() -> None:
    provider = make_provider()

    turn = provider._parse_response(
        {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
    )

    assert turn.content == "done"
    assert turn.tool_calls == ()


def test_parse_multiple_tool_calls() -> None:
    provider = make_provider()

    turn = provider._parse_response(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "a",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"a.py"}',
                                },
                            },
                            {
                                "id": "b",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": '{"command":"pytest"}',
                                },
                            },
                        ],
                    }
                }
            ]
        }
    )

    assert [call.name for call in turn.tool_calls] == ["read_file", "run_command"]
    assert turn.tool_calls[0].arguments == {"path": "a.py"}


def test_parse_rejects_duplicate_tool_call_ids() -> None:
    provider = make_provider()
    call = {
        "id": "duplicate",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
    }

    with pytest.raises(ProviderError, match="unique"):
        provider._parse_response(
            {"choices": [{"message": {"content": None, "tool_calls": [call, call]}}]}
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"choices": []}, "choices"),
        ({"choices": [{}]}, "message"),
        (
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "a",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "not-json",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            "arguments",
        ),
        (
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "a",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "[]",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            "object",
        ),
    ],
)
def test_parse_rejects_malformed_responses(
    payload: dict[str, object], message: str
) -> None:
    provider = make_provider()

    with pytest.raises(ProviderError, match=message):
        provider._parse_response(payload)


def test_complete_posts_model_messages_and_tools() -> None:
    observed: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed["path"] = request.url.path
        observed["authorization"] = request.headers["Authorization"]
        observed["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "done"}}]},
        )

    provider = make_provider(handler)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    turn = provider.complete([Message(Role.USER, "work")], tools)

    assert turn.content == "done"
    assert observed == {
        "path": "/v1/chat/completions",
        "authorization": "Bearer top-secret",
        "body": {
            "model": "test-model",
            "messages": [{"role": "user", "content": "work"}],
            "tools": tools,
            "tool_choice": "auto",
        },
    }


def test_complete_retries_rate_limit_then_succeeds() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    turn = make_provider(handler, max_retries=1).complete(
        [Message(Role.USER, "work")], []
    )

    assert turn.content == "ok"
    assert attempts == 2


def test_complete_does_not_retry_authentication_error_or_leak_key() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            401,
            json={"error": {"message": "invalid token top-secret"}},
        )

    with pytest.raises(ProviderError) as captured:
        make_provider(handler, max_retries=3).complete([Message(Role.USER, "work")], [])

    assert attempts == 1
    assert "top-secret" not in str(captured.value)


def test_complete_reports_safe_provider_error_message() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "selected model does not support tools",
                    "type": "invalid_request_error",
                }
            },
        )

    with pytest.raises(ProviderError, match="does not support tools"):
        make_provider(handler).complete([Message(Role.USER, "work")], [])
