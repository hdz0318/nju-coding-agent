from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from coding_agent.models import ToolResult
from coding_agent.security import PathSecurityError, resolve_workspace_path
from coding_agent.tools.base import Tool, ToolContext

_IGNORED_DIRECTORIES = {".git", ".coding-agent", ".venv", ".venv-verify"}
_MAX_OUTPUT_CHARS = 40_000
_MAX_INPUT_BYTES = 2_000_000
_MAX_ENTRIES = 10_000


def make_file_tools() -> list[Tool]:
    return [
        Tool(
            "list_files",
            "List files and directories below a workspace-relative path.",
            _schema(
                {
                    "path": {"type": "string"},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                ["path", "depth"],
            ),
            _list_files,
        ),
        Tool(
            "read_file",
            "Read a UTF-8 text file with numbered lines.",
            _schema(
                {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                ["path"],
            ),
            _read_file,
        ),
        Tool(
            "write_file",
            "Create or replace a UTF-8 text file.",
            _schema(
                {"path": {"type": "string"}, "content": {"type": "string"}},
                ["path", "content"],
            ),
            _write_file,
        ),
        Tool(
            "replace_in_file",
            "Replace an exact text fragment only when its occurrence count matches.",
            _schema(
                {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "expected_replacements": {"type": "integer", "minimum": 1},
                },
                ["path", "old", "new", "expected_replacements"],
            ),
            _replace_in_file,
        ),
    ]


def _schema(
    properties: dict[str, dict[str, Any]], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _relative(path: Path, workspace: Path) -> str:
    return path.relative_to(workspace.resolve()).as_posix()


def _clip(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    removed = len(text) - _MAX_OUTPUT_CHARS
    half = (_MAX_OUTPUT_CHARS - 64) // 2
    return f"{text[:half]}\n...[clipped {removed} characters]...\n{text[-half:]}"


def _list_files(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    supplied = cast(str, arguments["path"])
    depth = cast(int, arguments["depth"])
    target = resolve_workspace_path(context.workspace, supplied)
    if not target.is_dir():
        return ToolResult(False, error=f"directory does not exist: {supplied}")

    entries: list[str] = []
    truncated = False

    def visit(directory: Path, remaining: int) -> None:
        nonlocal truncated
        try:
            children = sorted(directory.iterdir(), key=lambda item: item.name.lower())
        except OSError as exc:
            entries.append(f"[unreadable: {exc.__class__.__name__}]")
            return
        for child in children:
            if len(entries) >= _MAX_ENTRIES:
                truncated = True
                return
            if child.name in _IGNORED_DIRECTORIES:
                continue
            if _is_reparse_point(child):
                continue
            try:
                confined = resolve_workspace_path(
                    context.workspace, _relative(child, context.workspace)
                )
            except PathSecurityError:
                continue
            relative = _relative(confined, context.workspace)
            if confined.is_dir():
                entries.append(f"{relative}/")
                if remaining > 1:
                    visit(confined, remaining - 1)
                    if truncated:
                        return
            else:
                entries.append(relative)

    visit(target, depth)
    output = _clip("\n".join(entries))
    return ToolResult(
        True,
        output=output,
        metadata={"entries": len(entries), "truncated": truncated},
    )


def _is_reparse_point(path: Path) -> bool:
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return True
    return path.is_symlink() or bool(attributes & 0x400)


def _read_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    supplied = cast(str, arguments["path"])
    target = resolve_workspace_path(context.workspace, supplied)
    if not target.is_file():
        return ToolResult(False, error=f"file does not exist: {supplied}")
    if target.stat().st_size > _MAX_INPUT_BYTES:
        return ToolResult(
            False,
            error=f"file is too large to read safely: {supplied}",
        )
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ToolResult(False, error=f"file is not valid UTF-8 text: {supplied}")

    lines = text.splitlines()
    start = cast(int, arguments.get("start_line", 1))
    end = cast(int, arguments.get("end_line", len(lines)))
    if end < start:
        return ToolResult(False, error="end_line must be greater than start_line")
    selected = [
        f"{number}: {lines[number - 1]}"
        for number in range(start, min(end, len(lines)) + 1)
    ]
    return ToolResult(
        True,
        output=_clip("\n".join(selected)),
        metadata={"path": _relative(target, context.workspace), "lines": len(lines)},
    )


def _write_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    supplied = cast(str, arguments["path"])
    content = cast(str, arguments["content"])
    target = resolve_workspace_path(context.workspace, supplied)
    if target.exists() and target.is_dir():
        return ToolResult(False, error=f"path is a directory: {supplied}")
    if (
        target.exists()
        and context.approval_mode == "ask"
        and not context.approve(f"Replace existing file {supplied}?")
    ):
        return ToolResult(False, error=f"approval denied for overwrite: {supplied}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="")
    return ToolResult(
        True,
        output=f"wrote {supplied}",
        metadata={
            "path": _relative(target, context.workspace),
            "bytes": len(content.encode("utf-8")),
        },
    )


def _replace_in_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    supplied = cast(str, arguments["path"])
    old = cast(str, arguments["old"])
    new = cast(str, arguments["new"])
    expected = cast(int, arguments["expected_replacements"])
    if not old:
        return ToolResult(False, error="old text must not be empty")
    target = resolve_workspace_path(context.workspace, supplied)
    if not target.is_file():
        return ToolResult(False, error=f"file does not exist: {supplied}")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ToolResult(False, error=f"file is not valid UTF-8 text: {supplied}")
    actual = text.count(old)
    if actual != expected:
        return ToolResult(
            False,
            error=f"expected {expected} replacements but found {actual}: {supplied}",
        )
    updated = text.replace(old, new)
    target.write_text(updated, encoding="utf-8", newline="")
    return ToolResult(
        True,
        output=f"replaced {actual} occurrence(s) in {supplied}",
        metadata={
            "path": _relative(target, context.workspace),
            "replacements": actual,
            "bytes": len(updated.encode("utf-8")),
        },
    )
