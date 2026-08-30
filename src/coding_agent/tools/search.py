from __future__ import annotations

import fnmatch
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

from coding_agent.models import ToolResult
from coding_agent.security import PathSecurityError, resolve_workspace_path
from coding_agent.tools.base import Tool, ToolContext

_MAX_FILES = 10_000
_MAX_MATCHES = 200
_MAX_OUTPUT_CHARS = 40_000
_MAX_INPUT_BYTES = 2_000_000
_IGNORED_PARTS = {".git", ".coding-agent", ".venv", ".venv-verify"}


def make_search_tool() -> Tool:
    return Tool(
        "search_text",
        "Search UTF-8 workspace text and return path, line number, and line.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            },
            "required": ["query", "path", "glob"],
            "additionalProperties": False,
        },
        _search_text,
    )


def _search_text(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    query = cast(str, arguments["query"])
    supplied = cast(str, arguments["path"])
    glob = cast(str, arguments["glob"])
    if not query:
        return ToolResult(False, error="search query must not be empty")
    target = resolve_workspace_path(context.workspace, supplied)
    if not target.exists():
        return ToolResult(False, error=f"search path does not exist: {supplied}")

    matches = _search_with_rg(query, target, glob, context.workspace)
    engine = "ripgrep"
    if matches is None:
        matches = _search_with_python(query, target, glob, context.workspace)
        engine = "python"
    output = "\n".join(matches) if matches else "No matches found."
    if len(output) > _MAX_OUTPUT_CHARS:
        output = output[:_MAX_OUTPUT_CHARS] + "\n...[search output clipped]..."
    return ToolResult(
        True,
        output=output,
        metadata={"matches": len(matches), "engine": engine},
    )


def _search_with_rg(
    query: str, target: Path, glob: str, workspace: Path
) -> list[str] | None:
    executable = shutil.which("rg")
    if executable is None:
        return None
    command = [executable, "--json", "--glob", glob, "--", query, str(target)]
    completed = subprocess.run(
        command,
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if completed.returncode not in {0, 1}:
        return None
    matches: list[str] = []
    for raw_line in completed.stdout.splitlines():
        try:
            event: object = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        event_data = cast(dict[str, object], event)
        if event_data.get("type") != "match":
            continue
        data_value = event_data.get("data")
        if not isinstance(data_value, dict):
            continue
        data = cast(dict[str, object], data_value)
        path_data_value = data.get("path")
        lines_data_value = data.get("lines")
        line_number: object = data.get("line_number")
        if not isinstance(path_data_value, dict) or not isinstance(
            lines_data_value, dict
        ):
            continue
        path_data = cast(dict[str, object], path_data_value)
        lines_data = cast(dict[str, object], lines_data_value)
        path_text: object = path_data.get("text")
        line_text: object = lines_data.get("text")
        if (
            not isinstance(path_text, str)
            or not isinstance(line_text, str)
            or not isinstance(line_number, int)
        ):
            continue
        path = Path(path_text)
        if not path.is_absolute():
            path = workspace / path
        try:
            relative = path.resolve().relative_to(workspace.resolve()).as_posix()
            resolve_workspace_path(workspace, relative)
        except (OSError, PathSecurityError, ValueError):
            continue
        matches.append(f"{relative}:{line_number}:{line_text.rstrip()}")
        if len(matches) >= _MAX_MATCHES:
            break
    return matches


def _search_with_python(
    query: str, target: Path, glob: str, workspace: Path
) -> list[str]:
    candidates = [target] if target.is_file() else target.rglob("*")
    matches: list[str] = []
    visited = 0
    for path in candidates:
        if not path.is_file() or any(part in _IGNORED_PARTS for part in path.parts):
            continue
        try:
            relative = path.relative_to(workspace).as_posix()
            safe_path = resolve_workspace_path(workspace, relative)
        except (OSError, PathSecurityError, ValueError):
            continue
        if not (
            fnmatch.fnmatch(safe_path.name, glob) or fnmatch.fnmatch(relative, glob)
        ):
            continue
        visited += 1
        if visited > _MAX_FILES:
            break
        try:
            if safe_path.stat().st_size > _MAX_INPUT_BYTES:
                continue
            text = safe_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if query in line:
                matches.append(f"{relative}:{line_number}:{line}")
                if len(matches) >= _MAX_MATCHES:
                    return matches
    return matches
