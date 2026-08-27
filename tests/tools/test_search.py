from __future__ import annotations

from pathlib import Path

from coding_agent.models import ToolCall
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.search import make_search_tool


def context(workspace: Path) -> ToolContext:
    return ToolContext(workspace, "auto", lambda _reason: True, 30)


def test_search_finds_unicode_content_and_respects_glob(tmp_path: Path) -> None:
    (tmp_path / "代码.py").write_text("第一行\n需要查找\n", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("需要查找\n", encoding="utf-8")
    registry = ToolRegistry([make_search_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "search_text",
            {"query": "需要查找", "path": ".", "glob": "*.py"},
        ),
        context(tmp_path),
    )

    assert result.ok
    assert "代码.py:2:需要查找" in result.output
    assert "ignore.txt" not in result.output
    assert result.metadata["matches"] == 1


def test_search_reports_no_matches(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("nothing", encoding="utf-8")
    registry = ToolRegistry([make_search_tool()])

    result = registry.execute(
        ToolCall(
            "1", "search_text", {"query": "missing", "path": ".", "glob": "*"}
        ),
        context(tmp_path),
    )

    assert result.ok
    assert result.output == "No matches found."


def test_search_rejects_path_escape(tmp_path: Path) -> None:
    registry = ToolRegistry([make_search_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "search_text",
            {"query": "x", "path": "../outside", "glob": "*"},
        ),
        context(tmp_path),
    )

    assert not result.ok
    assert "workspace" in (result.error or "")

