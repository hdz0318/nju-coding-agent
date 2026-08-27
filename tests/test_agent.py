from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coding_agent.agent import Agent
from coding_agent.models import (
    AssistantTurn,
    Message,
    TerminationReason,
    ToolCall,
    ToolResult,
)
from coding_agent.provider import ProviderError
from coding_agent.session import SessionStore
from coding_agent.tools.base import Tool, ToolContext, ToolRegistry


class ScriptedProvider:
    def __init__(self, responses: list[AssistantTurn | BaseException]) -> None:
        self.responses = responses
        self.observed_messages: list[tuple[Message, ...]] = []

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn:
        del tools
        self.observed_messages.append(tuple(messages))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def echo_tool() -> Tool:
    return Tool(
        "echo",
        "Echo text",
        {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        lambda arguments, _context: ToolResult(True, output=str(arguments["text"])),
    )


def make_agent(
    tmp_path: Path,
    provider: ScriptedProvider,
    *,
    max_steps: int = 10,
    context_budget: int = 10_000,
    registry: ToolRegistry | None = None,
) -> Agent:
    return Agent(
        provider=provider,
        registry=registry or ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=SessionStore(tmp_path).create(),
        max_steps=max_steps,
        context_char_budget=context_budget,
    )


def test_agent_executes_tool_then_finishes(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "echo", {"text": "hello"}),)),
            AssistantTurn("Task complete.", ()),
        ]
    )
    agent = make_agent(tmp_path, provider)

    result = agent.run("Echo hello")

    assert result.reason is TerminationReason.COMPLETED
    assert result.final_text == "Task complete."
    assert result.steps == 2
    assert any(
        message.tool_call_id == "1" and "hello" in (message.content or "")
        for message in provider.observed_messages[1]
    )


def test_agent_executes_multiple_tool_calls_in_order(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (
                    ToolCall("1", "echo", {"text": "first"}),
                    ToolCall("2", "echo", {"text": "second"}),
                ),
            ),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(tmp_path, provider).run("Run two tools")

    tool_messages = [
        message
        for message in provider.observed_messages[1]
        if message.tool_call_id is not None
    ]
    assert result.reason is TerminationReason.COMPLETED
    assert [message.tool_call_id for message in tool_messages] == ["1", "2"]


def test_unknown_tool_error_is_returned_to_model(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "missing", {}),)),
            AssistantTurn("recovered", ()),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "verified"}),)),
            AssistantTurn("recovered with evidence", ()),
        ]
    )

    result = make_agent(tmp_path, provider).run("Try a tool")

    tool_message = provider.observed_messages[1][-1]
    assert result.reason is TerminationReason.COMPLETED
    assert "unknown tool" in (tool_message.content or "")
    assert result.final_text == "recovered with evidence"


def test_agent_does_not_complete_immediately_after_failed_tool_result(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "missing", {}),)),
            AssistantTurn("Everything passed.", ()),
            AssistantTurn("It still passed.", ()),
        ]
    )

    result = make_agent(tmp_path, provider, max_steps=3).run("Verify the work")

    assert result.reason is TerminationReason.MAX_STEPS
    assert result.steps == 3
    assert any(
        message.role.value == "user" and "failed" in (message.content or "").lower()
        for message in provider.observed_messages[-1]
    )


def test_successful_non_command_does_not_clear_failed_command_verification(
    tmp_path: Path,
) -> None:
    failing_command = Tool(
        "run_command",
        "Fail a verification command",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        lambda _arguments, _context: ToolResult(False, error="tests failed"),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (ToolCall("1", "run_command", {"command": "tests"}),),
            ),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "edited"}),)),
            AssistantTurn("Everything passed.", ()),
            AssistantTurn("Still complete.", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=4,
        registry=ToolRegistry([echo_tool(), failing_command]),
    ).run("Fix and verify")

    assert result.reason is TerminationReason.MAX_STEPS
    assert any(
        "successful run_command" in (message.content or "")
        for message in provider.observed_messages[-1]
    )


def test_three_identical_calls_trigger_repetition_guard(tmp_path: Path) -> None:
    repeated = AssistantTurn(None, (ToolCall("same", "echo", {"text": "x"}),))
    provider = ScriptedProvider([repeated, repeated, repeated])

    result = make_agent(tmp_path, provider).run("Do not loop")

    assert result.reason is TerminationReason.REPEATED_CALL
    assert result.steps == 3


def test_maximum_steps_terminates_tool_loop(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [AssistantTurn(None, (ToolCall("1", "echo", {"text": "x"}),))]
    )

    result = make_agent(tmp_path, provider, max_steps=1).run("Keep working")

    assert result.reason is TerminationReason.MAX_STEPS
    assert result.steps == 1


def test_provider_error_returns_failure_result(tmp_path: Path) -> None:
    provider = ScriptedProvider([ProviderError("network unavailable")])

    result = make_agent(tmp_path, provider).run("Work")

    assert result.reason is TerminationReason.PROVIDER_ERROR
    assert "network unavailable" in result.final_text


def test_duplicate_provider_tool_ids_return_failure_result(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (
                    ToolCall("duplicate", "echo", {"text": "a"}),
                    ToolCall("duplicate", "echo", {"text": "b"}),
                ),
            )
        ]
    )

    result = make_agent(tmp_path, provider).run("Work")

    assert result.reason is TerminationReason.PROVIDER_ERROR
    assert "invalid tool-call ordering" in result.final_text


def test_keyboard_interrupt_returns_interrupted_result(tmp_path: Path) -> None:
    provider = ScriptedProvider([KeyboardInterrupt()])

    result = make_agent(tmp_path, provider).run("Work")

    assert result.reason is TerminationReason.INTERRUPTED


def test_run_persists_terminal_event_and_messages(tmp_path: Path) -> None:
    provider = ScriptedProvider([AssistantTurn("done", ())])
    agent = make_agent(tmp_path, provider)

    result = agent.run("Finish")
    session = SessionStore(tmp_path).open(result.session_id)
    events = session.load_events().events

    assert [event["event"] for event in events].count("message") == 3
    assert events[-1]["event"] == "completed"
