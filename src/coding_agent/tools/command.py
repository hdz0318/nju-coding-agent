from __future__ import annotations

import os
import re
import subprocess
import time
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from coding_agent.models import ToolResult
from coding_agent.tools.base import Tool, ToolContext

_MAX_OUTPUT_CHARS = 40_000


class CommandRisk(StrEnum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


_BLOCKED_PATTERNS = (
    r"\b(?:invoke-expression|iex)\b",
    r"-(?:encodedcommand|enc)\b",
    r"\b(?:format-volume|clear-disk|shutdown|stop-computer)\b",
    r"\bstart-process\b[^\r\n]*\b-verb\s+runas\b",
    r"\bgit\s+(?:reset\s+--hard|clean\s+-[a-z]*f|filter-repo)\b",
    r"\bgit\s+push\b[^\r\n]*(?:--force|-f)\b",
    r"\b(?:remove-item|rm|rmdir)\b[^\r\n]*(?:-recurse|-r)\b",
    r"\b(?:rm|rmdir)\s+-[a-z]*r[a-z]*f\b",
)

_CONFIRM_PATTERNS = (
    r"\b(?:remove-item|del|erase|rmdir|move-item|rename-item)\b",
    r"\bgit\s+(?:commit|push|rebase|merge|checkout|switch|branch\s+-[dD])\b",
    r"\b(?:pip|uv|npm|pnpm|yarn)\s+(?:install|add|remove|uninstall)\b",
    r"\b(?:invoke-webrequest|curl|wget)\b",
    r"\b(?:python|py|powershell|pwsh|cmd)\s+(?:-c|/c|-command)\b",
)


def classify_command(command: str, workspace: Path) -> CommandRisk:
    normalized = command.strip().lower()
    if not normalized:
        return CommandRisk.BLOCKED
    if any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in _BLOCKED_PATTERNS
    ):
        return CommandRisk.BLOCKED
    if _contains_outside_path(command, workspace):
        return CommandRisk.BLOCKED
    if any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in _CONFIRM_PATTERNS
    ):
        return CommandRisk.CONFIRM
    return CommandRisk.SAFE


def _contains_outside_path(command: str, workspace: Path) -> bool:
    for match in re.finditer(r"[A-Za-z]:[\\/][^;&|\"'\r\n]*", command):
        raw = match.group(0).strip()
        try:
            candidate = Path(raw).resolve(strict=False)
            common = os.path.commonpath((str(workspace.resolve()), str(candidate)))
        except (OSError, ValueError):
            return True
        if os.path.normcase(common) != os.path.normcase(str(workspace.resolve())):
            return True
    return False


def make_command_tool() -> Tool:
    return Tool(
        "run_command",
        "Run a bounded PowerShell command in the workspace.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        _run_command,
    )


def _run_command(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    command = cast(str, arguments["command"])
    requested_timeout = cast(
        int, arguments.get("timeout_seconds", context.command_timeout)
    )
    timeout = min(requested_timeout, context.command_timeout)
    risk = classify_command(command, context.workspace)
    if risk is CommandRisk.BLOCKED:
        return ToolResult(
            False, error="blocked command: command violates safety policy"
        )
    if (
        risk is CommandRisk.CONFIRM
        and context.approval_mode == "ask"
        and not context.approve(f"Run command requiring confirmation?\n{command}")
    ):
        return ToolResult(False, error="approval denied for command")

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            cwd=context.workspace,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = _combine_output(_to_text(exc.stdout), _to_text(exc.stderr))
        return ToolResult(
            False,
            output=_clip_output(output),
            error=f"command timed out after {timeout} seconds",
            metadata={
                "timed_out": True,
                "duration_seconds": round(time.perf_counter() - started, 3),
            },
        )
    output = _combine_output(completed.stdout, completed.stderr)
    return ToolResult(
        completed.returncode == 0,
        output=_clip_output(output),
        error=None
        if completed.returncode == 0
        else f"command exited with code {completed.returncode}",
        metadata={
            "exit_code": completed.returncode,
            "timed_out": False,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "risk": risk.value,
        },
    )


def _to_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _combine_output(stdout: str, stderr: str) -> str:
    parts = [part.rstrip() for part in (stdout, stderr) if part.rstrip()]
    return "\n".join(parts)


def _clip_output(output: str) -> str:
    if len(output) <= _MAX_OUTPUT_CHARS:
        return output
    half = (_MAX_OUTPUT_CHARS - 80) // 2
    removed = len(output) - (half * 2)
    return f"{output[:half]}\n...[clipped {removed} characters]...\n{output[-half:]}"
