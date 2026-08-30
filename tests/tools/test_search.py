from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import coding_agent.tools.search as search_module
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
        ToolCall("1", "search_text", {"query": "missing", "path": ".", "glob": "*"}),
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


def test_python_search_skips_oversized_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module.shutil, "which", lambda _name: None)
    (tmp_path / "huge.txt").write_text("x" * 2_000_001 + "needle", encoding="utf-8")
    (tmp_path / "small.txt").write_text("needle", encoding="utf-8")

    result = ToolRegistry([make_search_tool()]).execute(
        ToolCall(
            "1",
            "search_text",
            {"query": "needle", "path": ".", "glob": "*.txt"},
        ),
        context(tmp_path),
    )

    assert result.ok
    assert "small.txt" in result.output
    assert "huge.txt" not in result.output


def test_python_search_does_not_read_sensitive_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module.shutil, "which", lambda _name: None)
    (tmp_path / ".env").write_text("API_KEY=must-not-leak\n", encoding="utf-8")

    result = ToolRegistry([make_search_tool()]).execute(
        ToolCall(
            "1",
            "search_text",
            {"query": "must-not-leak", "path": ".", "glob": "*"},
        ),
        context(tmp_path),
    )

    assert result.ok
    assert result.output == "No matches found."
    assert result.metadata["engine"] == "python"


def test_ripgrep_results_from_sensitive_dotenv_file_are_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("API_KEY=must-not-leak\n", encoding="utf-8")
    event = {
        "type": "match",
        "data": {
            "path": {"text": str(dotenv_path)},
            "lines": {"text": "API_KEY=must-not-leak\n"},
            "line_number": 1,
        },
    }
    completed = subprocess.CompletedProcess(
        args=["rg"],
        returncode=0,
        stdout=json.dumps(event),
        stderr="",
    )
    monkeypatch.setattr(search_module.shutil, "which", lambda _name: "rg")
    monkeypatch.setattr(
        search_module.subprocess, "run", lambda *_args, **_kwargs: completed
    )

    result = ToolRegistry([make_search_tool()]).execute(
        ToolCall(
            "1",
            "search_text",
            {"query": "must-not-leak", "path": ".", "glob": "*"},
        ),
        context(tmp_path),
    )

    assert result.ok
    assert result.output == "No matches found."
    assert result.metadata["engine"] == "ripgrep"
