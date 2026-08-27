from __future__ import annotations

import json

import pytest

from coding_agent.context import (
    ContextInvariantError,
    Conversation,
    clip_text,
)
from coding_agent.models import Message, Role, ToolCall


def tool_group(index: int, output_size: int = 250) -> list[Message]:
    call_id = f"call-{index}"
    return [
        Message(
            Role.ASSISTANT,
            f"Inspecting file {index}",
            tool_calls=(
                ToolCall(call_id, "read_file", {"path": f"file-{index}.py"}),
            ),
        ),
        Message(
            Role.TOOL,
            json.dumps(
                {
                    "ok": True,
                    "output": "x" * output_size,
                    "metadata": {"path": f"file-{index}.py"},
                }
            ),
            tool_call_id=call_id,
            name="read_file",
        ),
    ]


def populated_conversation(budget: int = 700) -> Conversation:
    conversation = Conversation("system rules", "fix the project", budget)
    for index in range(4):
        for message in tool_group(index):
            conversation.add(message)
    return conversation


def test_clip_text_preserves_head_and_tail() -> None:
    clipped = clip_text("abcdefghij", 8)

    assert clipped.startswith("ab")
    assert clipped.endswith("ij")
    assert "clipped 6 characters" in clipped


def test_add_rejects_orphan_tool_result() -> None:
    conversation = Conversation("system", "task", 1_000)

    with pytest.raises(ContextInvariantError, match="orphan"):
        conversation.add(
            Message(Role.TOOL, "result", tool_call_id="missing", name="read_file")
        )


def test_add_requires_every_pending_tool_result() -> None:
    conversation = Conversation("system", "task", 1_000)
    conversation.add(
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(
                ToolCall("a", "read_file", {"path": "a"}),
                ToolCall("b", "read_file", {"path": "b"}),
            ),
        )
    )
    conversation.add(Message(Role.TOOL, "a", tool_call_id="a", name="read_file"))

    with pytest.raises(ContextInvariantError, match="pending"):
        conversation.add(Message(Role.USER, "continue"))


def test_compaction_preserves_tool_groups() -> None:
    conversation = populated_conversation()

    report = conversation.compact()

    ids = {
        call.id for message in conversation.messages for call in message.tool_calls
    }
    assert all(
        message.tool_call_id in ids
        for message in conversation.messages
        if message.role is Role.TOOL
    )
    assert report.removed_characters > 0


def test_context_keeps_system_task_and_latest_group() -> None:
    conversation = populated_conversation()
    original = conversation.messages
    latest = original[-2:]

    conversation.compact()

    assert conversation.messages[0] == original[0]
    assert conversation.messages[1] == original[1]
    assert conversation.messages[-2:] == latest


def test_compaction_summary_names_tool_and_path() -> None:
    conversation = populated_conversation()

    conversation.compact()

    summaries = [
        message.content or ""
        for message in conversation.messages
        if message.role is Role.SYSTEM and message is not conversation.messages[0]
    ]
    assert any("read_file" in summary for summary in summaries)
    assert any("file-0.py" in summary for summary in summaries)


def test_compaction_is_noop_below_budget() -> None:
    conversation = Conversation("system", "task", 5_000)
    for message in tool_group(1, output_size=10):
        conversation.add(message)
    before = conversation.messages

    report = conversation.compact()

    assert conversation.messages == before
    assert report.removed_characters == 0


def test_compaction_reports_when_protected_content_exceeds_budget() -> None:
    conversation = Conversation("s" * 800, "t" * 800, 1_000)

    report = conversation.compact()

    assert report.still_over_budget
    assert conversation.messages[0].content == "s" * 800
    assert conversation.messages[1].content == "t" * 800
