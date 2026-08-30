from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from coding_agent.agent import Agent
from coding_agent.models import (
    AssistantTurn,
    Message,
    Role,
    TerminationReason,
    ToolCall,
    ToolResult,
)
from coding_agent.provider import ProviderError
from coding_agent.session import SessionStore, message_to_dict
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
        lambda _arguments, _context: ToolResult(
            False,
            error="tests failed",
            metadata={"verification_candidate": "test"},
        ),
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


def test_help_command_cannot_clear_write_verification_debt(tmp_path: Path) -> None:
    write_tool = Tool(
        "write_file",
        "write",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(True),
    )
    command_tool = Tool(
        "run_command",
        "run",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        lambda _arguments, _context: ToolResult(True, output="pytest usage"),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "write_file", {}),)),
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "2",
                        "run_command",
                        {"command": "python -m pytest --help"},
                    ),
                ),
            ),
            AssistantTurn("done", ()),
            AssistantTurn("still done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=4,
        registry=ToolRegistry([write_tool, command_tool]),
    ).run("write and verify")

    assert result.reason is TerminationReason.MAX_STEPS


def test_confirm_command_after_verification_creates_new_debt(tmp_path: Path) -> None:
    results = iter(
        (
            ToolResult(
                True,
                output="Ran 1 test in 0.001s\nOK",
                metadata={"verification_kind": "test"},
            ),
            ToolResult(
                True,
                metadata={"workspace_mutation_possible": True},
            ),
        )
    )
    command_tool = Tool(
        "run_command",
        "run",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        lambda _arguments, _context: next(results),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (ToolCall("1", "run_command", {"command": "python -m unittest"}),),
            ),
            AssistantTurn(
                None,
                (ToolCall("2", "run_command", {"command": "Set-Content a.py x"}),),
            ),
            AssistantTurn("done", ()),
            AssistantTurn("still done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=4,
        registry=ToolRegistry([command_tool]),
    ).run("verify then edit")

    assert result.reason is TerminationReason.MAX_STEPS


def test_unrelated_success_does_not_clear_failed_write(tmp_path: Path) -> None:
    failed_write = Tool(
        "write_file",
        "write",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(False, error="write failed"),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "write_file", {}),)),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "read"}),)),
            AssistantTurn("done", ()),
            AssistantTurn("still done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=4,
        registry=ToolRegistry([failed_write, echo_tool()]),
    ).run("write")

    assert result.reason is TerminationReason.MAX_STEPS


def test_resume_replays_unverified_write_debt(tmp_path: Path) -> None:
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "task"),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("write", "write_file", {"path": "a.py"}),),
        ),
        Message(
            Role.TOOL,
            json.dumps({"ok": True, "output": "", "error": None, "metadata": {}}),
            tool_call_id="write",
            name="write_file",
        ),
    ]
    provider = ScriptedProvider(
        [AssistantTurn("done", ()), AssistantTurn("still done", ())]
    )

    result = make_agent(tmp_path, provider, max_steps=2).resume(messages)

    assert result.reason is TerminationReason.MAX_STEPS


def test_resume_replays_write_debt_before_small_budget_compaction(
    tmp_path: Path,
) -> None:
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "task"),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("write", "write_file", {"path": "a.py"}),),
        ),
        Message(
            Role.TOOL,
            json.dumps({"ok": True, "output": "", "error": None, "metadata": {}}),
            tool_call_id="write",
            name="write_file",
        ),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("read", "read_file", {"path": "large.txt"}),),
        ),
        Message(
            Role.TOOL,
            json.dumps(
                {"ok": True, "output": "x" * 1_000, "error": None, "metadata": {}}
            ),
            tool_call_id="read",
            name="read_file",
        ),
    ]
    provider = ScriptedProvider(
        [AssistantTurn("done", ()), AssistantTurn("still done", ())]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=2,
        context_budget=200,
    ).resume(messages)

    assert result.reason is TerminationReason.MAX_STEPS


def test_success_on_different_inspection_target_does_not_clear_failure(
    tmp_path: Path,
) -> None:
    read_tool = Tool(
        "read_file",
        "read",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        lambda arguments, _context: ToolResult(
            arguments["path"] == "other.py",
            output="ok" if arguments["path"] == "other.py" else "",
            error=None if arguments["path"] == "other.py" else "missing",
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "read_file", {"path": "required.py"}),)),
            AssistantTurn(None, (ToolCall("2", "read_file", {"path": "other.py"}),)),
            AssistantTurn("done", ()),
            AssistantTurn("still done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        max_steps=4,
        registry=ToolRegistry([read_tool]),
    ).run("read required.py")

    assert result.reason is TerminationReason.MAX_STEPS


def test_corrected_read_on_same_target_clears_failure(tmp_path: Path) -> None:
    read_tool = Tool(
        "read_file",
        "read",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda arguments, _context: ToolResult(
            arguments.get("end_line", 0) >= arguments.get("start_line", 0),
            output="ok",
            error=(
                None
                if arguments.get("end_line", 0) >= arguments.get("start_line", 0)
                else "invalid line range"
            ),
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "1",
                        "read_file",
                        {"path": "same.py", "start_line": 3, "end_line": 1},
                    ),
                ),
            ),
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "2",
                        "read_file",
                        {"path": "same.py", "start_line": 1, "end_line": 1},
                    ),
                ),
            ),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        registry=ToolRegistry([read_tool]),
    ).run("read same.py")

    assert result.reason is TerminationReason.COMPLETED


def test_corrected_search_on_same_target_clears_failure(tmp_path: Path) -> None:
    search_tool = Tool(
        "search_text",
        "search",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda arguments, _context: ToolResult(
            bool(arguments.get("query")),
            output="ok",
            error=None if arguments.get("query") else "empty query",
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "1",
                        "search_text",
                        {"path": ".", "glob": "*.py", "query": ""},
                    ),
                ),
            ),
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "2",
                        "search_text",
                        {"path": ".", "glob": "*.py", "query": "needle"},
                    ),
                ),
            ),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        registry=ToolRegistry([search_tool]),
    ).run("search workspace")

    assert result.reason is TerminationReason.COMPLETED


def test_corrected_missing_target_argument_clears_generic_failure(
    tmp_path: Path,
) -> None:
    read_tool = Tool(
        "read_file",
        "read",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        lambda _arguments, _context: ToolResult(True, output="ok"),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "read_file", {}),)),
            AssistantTurn(
                None,
                (ToolCall("2", "read_file", {"path": "same.py"}),),
            ),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        registry=ToolRegistry([read_tool]),
    ).run("read same.py")

    assert result.reason is TerminationReason.COMPLETED


def test_successful_known_tool_recovers_unknown_tool_protocol_error(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "missing", {}),)),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "recovered"}),)),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(tmp_path, provider).run("recover")

    assert result.reason is TerminationReason.COMPLETED


def test_started_event_records_model_identity(tmp_path: Path) -> None:
    provider = ScriptedProvider([AssistantTurn("done", ())])
    agent = Agent(
        provider=provider,
        registry=ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=(session := SessionStore(tmp_path).create()),
        model_name="qwen3:8b",
        max_steps=1,
        context_char_budget=10_000,
    )

    agent.run("task")

    started = session.load_events().events[0]
    assert started["payload"]["model"] == "qwen3:8b"


def test_successful_structured_build_can_clear_write_debt(tmp_path: Path) -> None:
    write_tool = Tool(
        "write_file",
        "write",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(True),
    )
    build_tool = Tool(
        "run_command",
        "run",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        lambda _arguments, _context: ToolResult(
            True,
            output="wheel built",
            metadata={
                "verification_kind": "build",
                "workspace_mutation_possible": False,
            },
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "write_file", {}),)),
            AssistantTurn(
                None,
                (ToolCall("2", "run_command", {"command": "uv build"}),),
            ),
            AssistantTurn("done", ()),
        ]
    )

    result = make_agent(
        tmp_path,
        provider,
        registry=ToolRegistry([write_tool, build_tool]),
    ).run("write and build")

    assert result.reason is TerminationReason.COMPLETED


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


def test_chat_turns_share_complete_history_and_one_terminal_event(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "echo", {"text": "first"}),)),
            AssistantTurn("first done", ()),
            AssistantTurn("second done", ()),
        ]
    )
    session = SessionStore(tmp_path).create()
    agent = Agent(
        provider=provider,
        registry=ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=session,
        max_steps=3,
        context_char_budget=10_000,
    )

    agent.start_chat()
    first = agent.chat_turn("第一轮")
    second = agent.chat_turn("继续")
    agent.close_chat()

    second_request = provider.observed_messages[2]
    assert first.reason is TerminationReason.COMPLETED
    assert second.reason is TerminationReason.COMPLETED
    assert [message.role for message in second_request] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.USER,
    ]
    assert second_request[-1].content == "继续"
    events = session.load_events().events
    assert events[0]["payload"]["mode"] == "chat"
    assert [event["event"] for event in events].count("turn_completed") == 2
    assert [event["event"] for event in events].count("completed") == 1


def test_agent_rejects_mixed_or_duplicate_lifecycles(tmp_path: Path) -> None:
    agent = make_agent(
        tmp_path,
        ScriptedProvider([AssistantTurn("early", ()), AssistantTurn("one shot", ())]),
    )

    with pytest.raises(RuntimeError, match="not been started"):
        agent.chat_turn("early")
    agent.start_chat()
    with pytest.raises(RuntimeError, match="already started"):
        agent.start_chat()
    with pytest.raises(RuntimeError, match="already started"):
        agent.run("one shot")
    agent.close_chat()
    with pytest.raises(RuntimeError, match="not active"):
        agent.close_chat()


def test_chat_rejects_blank_task_without_provider_request(tmp_path: Path) -> None:
    provider = ScriptedProvider([AssistantTurn("unused", ())])
    agent = make_agent(tmp_path, provider)
    agent.start_chat()

    with pytest.raises(ValueError, match="must not be blank"):
        agent.chat_turn("   ")

    assert provider.observed_messages == []


def test_chat_max_steps_and_repetition_counters_reset_each_turn(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "echo", {"text": "same"}),)),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "same"}),)),
            AssistantTurn(None, (ToolCall("3", "echo", {"text": "same"}),)),
            AssistantTurn(None, (ToolCall("4", "echo", {"text": "same"}),)),
        ]
    )
    agent = make_agent(tmp_path, provider, max_steps=2)
    agent.start_chat()

    first = agent.chat_turn("first")
    second = agent.chat_turn("second")

    assert first.reason is TerminationReason.MAX_STEPS
    assert second.reason is TerminationReason.MAX_STEPS
    assert first.steps == 2
    assert second.steps == 2


def test_chat_provider_failure_preserves_history_for_retry(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [ProviderError("offline"), AssistantTurn("recovered", ())]
    )
    agent = make_agent(tmp_path, provider)
    agent.start_chat()

    failed = agent.chat_turn("first")
    recovered = agent.chat_turn("retry")

    assert failed.reason is TerminationReason.PROVIDER_ERROR
    assert recovered.reason is TerminationReason.COMPLETED
    assert [message.role for message in provider.observed_messages[1]] == [
        Role.SYSTEM,
        Role.USER,
        Role.USER,
    ]


def test_chat_verification_debt_survives_step_limit(tmp_path: Path) -> None:
    write = Tool(
        "write_file",
        "write",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(True),
    )
    verify = Tool(
        "run_command",
        "verify",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(
            True,
            metadata={
                "verification_kind": "test",
                "workspace_mutation_possible": False,
            },
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("w", "write_file", {}),)),
            AssistantTurn("premature", ()),
            AssistantTurn(None, (ToolCall("v", "run_command", {}),)),
            AssistantTurn("verified", ()),
        ]
    )
    agent = make_agent(
        tmp_path,
        provider,
        max_steps=1,
        registry=ToolRegistry([write, verify]),
    )
    agent.start_chat()

    first = agent.chat_turn("edit")
    second = agent.chat_turn("finish")
    third = agent.chat_turn("verify now")
    fourth = agent.chat_turn("report")

    assert first.reason is TerminationReason.MAX_STEPS
    assert second.reason is TerminationReason.MAX_STEPS
    assert third.reason is TerminationReason.MAX_STEPS
    assert fourth.reason is TerminationReason.COMPLETED
    assert any(
        message.role is Role.USER and "requires a successful" in (message.content or "")
        for message in provider.observed_messages[2]
    )


def test_restored_chat_waits_for_explicit_turn_and_keeps_turn_number(
    tmp_path: Path,
) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"mode": "chat"})
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "first"),
        Message(Role.ASSISTANT, "done"),
    ]
    for message in messages:
        session.append("message", {"message": message_to_dict(message)})
    session.append("turn_started", {"turn": 1, "task": "first"})
    session.append("turn_completed", {"turn": 1, "steps": 1})
    provider = ScriptedProvider([AssistantTurn("continued", ())])
    agent = Agent(
        provider=provider,
        registry=ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=session,
        max_steps=2,
        context_char_budget=10_000,
    )

    agent.start_chat(messages)
    assert provider.observed_messages == []
    agent.chat_turn("second")

    turn_started = [
        event
        for event in session.load_events().events
        if event["event"] == "turn_started"
    ]
    assert turn_started[-1]["payload"]["turn"] == 2
