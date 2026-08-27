from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coding_agent.agent import Agent
from coding_agent.models import AssistantTurn, Message, TerminationReason, ToolCall
from coding_agent.session import SessionStore
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.command import make_command_tool
from coding_agent.tools.files import make_file_tools
from coding_agent.tools.search import make_search_tool


class DemoProvider:
    def __init__(self) -> None:
        self.index = 0

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn:
        del tools
        if self.index:
            previous = messages[-1]
            assert previous.role.value == "tool"
            assert previous.content is not None
            assert json.loads(previous.content)["ok"] is True
        turns = [
            AssistantTurn(
                None,
                (ToolCall("read", "read_file", {"path": "calculator.py"}),),
            ),
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "edit",
                        "replace_in_file",
                        {
                            "path": "calculator.py",
                            "old": "return a - b",
                            "new": "return a + b",
                            "expected_replacements": 1,
                        },
                    ),
                ),
            ),
            AssistantTurn(
                None,
                (
                    ToolCall(
                        "test",
                        "run_command",
                        {
                            "command": (f"{Path(sys.executable).name} -m pytest -q"),
                            "timeout_seconds": 60,
                        },
                    ),
                ),
            ),
            AssistantTurn("Fixed addition and verified the test suite.", ()),
        ]
        turn = turns[self.index]
        self.index += 1
        return turn


def test_offline_agent_reads_edits_tests_and_finishes(tmp_path: Path) -> None:
    (tmp_path / "calculator.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (tmp_path / "test_calculator.py").write_text(
        "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    session = SessionStore(tmp_path).create()
    registry = ToolRegistry(
        [*make_file_tools(), make_search_tool(), make_command_tool()]
    )
    agent = Agent(
        provider=DemoProvider(),
        registry=registry,
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 90),
        session=session,
        max_steps=10,
        context_char_budget=20_000,
    )

    result = agent.run("Fix calculator addition and run tests")

    assert result.reason is TerminationReason.COMPLETED
    assert "return a + b" in (tmp_path / "calculator.py").read_text(encoding="utf-8")
    events = session.load_events().events
    tool_results = [
        event
        for event in events
        if event.get("event") == "message"
        and isinstance(event.get("payload"), dict)
        and event["payload"].get("message", {}).get("role") == "tool"
    ]
    assert len(tool_results) == 3
    last_content = tool_results[-1]["payload"]["message"]["content"]
    assert json.loads(last_content)["ok"] is True
    assert "passed" in json.loads(last_content)["output"]
    assert events[-1]["event"] == "completed"
