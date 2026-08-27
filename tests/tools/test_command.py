from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent.models import ToolCall
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.command import (
    CommandRisk,
    classify_command,
    make_command_tool,
)


@pytest.mark.parametrize(
    "command", ["git status --short", "python -m pytest -q", "Get-ChildItem"]
)
def test_classifies_read_only_commands_as_safe(command: str, tmp_path: Path) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.SAFE


@pytest.mark.parametrize(
    "command",
    [
        "Remove-Item -Recurse project",
        "git reset --hard",
        "Invoke-Expression $x",
        "powershell -EncodedCommand AAAA",
        "Get-Content C:\\Windows\\win.ini",
    ],
)
def test_classifies_dangerous_commands_as_blocked(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


@pytest.mark.parametrize(
    "command", ["Remove-Item a.txt", "git commit -m test", "uv add requests"]
)
def test_classifies_mutating_commands_for_confirmation(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.CONFIRM


def make_context(
    workspace: Path,
    *,
    approval_mode: str = "auto",
    approve: bool = True,
    timeout: int = 30,
) -> ToolContext:
    return ToolContext(workspace, approval_mode, lambda _reason: approve, timeout)


def test_command_captures_stdout(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Write-Output hello"}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.output.strip() == "hello"
    assert result.metadata["exit_code"] == 0


def test_command_returns_nonzero_exit_and_stderr(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": "Write-Error bad; exit 3", "timeout_seconds": 10},
        ),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "bad" in result.output
    assert result.metadata["exit_code"] == 3


def test_command_timeout_is_reported(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": "Start-Sleep -Seconds 2", "timeout_seconds": 1},
        ),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "timed out" in (result.error or "")
    assert result.metadata["timed_out"] is True


def test_denied_confirmation_does_not_run_command(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("keep", encoding="utf-8")
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Remove-Item a.txt"}),
        make_context(tmp_path, approval_mode="ask", approve=False),
    )

    assert not result.ok
    assert target.exists()


def test_blocked_command_never_runs_in_auto_mode(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "git reset --hard"}),
        make_context(tmp_path, approval_mode="auto"),
    )

    assert not result.ok
    assert "blocked" in (result.error or "")
