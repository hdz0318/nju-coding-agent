from __future__ import annotations

from pathlib import Path

from coding_agent.models import ToolCall
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.files import make_file_tools


def make_context(workspace: Path, approvals: list[str] | None = None) -> ToolContext:
    def approve(reason: str) -> bool:
        if approvals is not None:
            approvals.append(reason)
        return True

    return ToolContext(
        workspace=workspace,
        approval_mode="ask",
        approve=approve,
        command_timeout=30,
    )


def make_registry() -> ToolRegistry:
    return ToolRegistry(make_file_tools())


def test_registry_rejects_unknown_tool(tmp_path: Path) -> None:
    result = make_registry().execute(
        ToolCall("1", "missing", {}), make_context(tmp_path)
    )

    assert not result.ok
    assert "unknown tool" in (result.error or "")


def test_registry_rejects_missing_required_argument(tmp_path: Path) -> None:
    result = make_registry().execute(
        ToolCall("1", "read_file", {}), make_context(tmp_path)
    )

    assert not result.ok
    assert "path" in (result.error or "")


def test_write_and_read_unicode_file(tmp_path: Path) -> None:
    registry = make_registry()
    context = make_context(tmp_path)

    written = registry.execute(
        ToolCall(
            "1", "write_file", {"path": "目录/说明.txt", "content": "第一行\n第二行"}
        ),
        context,
    )
    read = registry.execute(
        ToolCall(
            "2",
            "read_file",
            {"path": "目录/说明.txt", "start_line": 2, "end_line": 2},
        ),
        context,
    )

    assert written.ok
    assert written.metadata["path"] == "目录/说明.txt"
    assert read.ok
    assert read.output == "2: 第二行"


def test_overwriting_file_requests_approval(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("old", encoding="utf-8")
    approvals: list[str] = []

    result = make_registry().execute(
        ToolCall("1", "write_file", {"path": "a.txt", "content": "new"}),
        make_context(tmp_path, approvals),
    )

    assert result.ok
    assert target.read_text(encoding="utf-8") == "new"
    assert len(approvals) == 1
    assert "a.txt" in approvals[0]


def test_denied_overwrite_preserves_file(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("old", encoding="utf-8")
    context = ToolContext(tmp_path, "ask", lambda _reason: False, 30)

    result = make_registry().execute(
        ToolCall("1", "write_file", {"path": "a.txt", "content": "new"}),
        context,
    )

    assert not result.ok
    assert target.read_text(encoding="utf-8") == "old"


def test_replace_rejects_ambiguous_match(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("x x", encoding="utf-8")

    result = make_registry().execute(
        ToolCall(
            "1",
            "replace_in_file",
            {
                "path": "a.txt",
                "old": "x",
                "new": "y",
                "expected_replacements": 1,
            },
        ),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "expected 1" in (result.error or "")
    assert target.read_text(encoding="utf-8") == "x x"


def test_replace_updates_exact_number_of_matches(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("x x", encoding="utf-8")

    result = make_registry().execute(
        ToolCall(
            "1",
            "replace_in_file",
            {
                "path": "a.txt",
                "old": "x",
                "new": "y",
                "expected_replacements": 2,
            },
        ),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata["replacements"] == 2
    assert target.read_text(encoding="utf-8") == "y y"


def test_list_files_obeys_depth_and_ignores_git(tmp_path: Path) -> None:
    (tmp_path / "top.txt").write_text("", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "nested.txt").write_text("", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret").write_text("", encoding="utf-8")

    result = make_registry().execute(
        ToolCall("1", "list_files", {"path": ".", "depth": 1}),
        make_context(tmp_path),
    )

    assert result.ok
    assert "top.txt" in result.output
    assert "folder/" in result.output
    assert "nested.txt" not in result.output
    assert ".git" not in result.output


def test_file_tool_rejects_path_escape(tmp_path: Path) -> None:
    result = make_registry().execute(
        ToolCall("1", "read_file", {"path": "../secret.txt"}),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "workspace" in (result.error or "")
