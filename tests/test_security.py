from __future__ import annotations

import os
from pathlib import Path

import pytest

from coding_agent.security import PathSecurityError, resolve_workspace_path


def test_resolves_relative_unicode_path(tmp_path: Path) -> None:
    target = tmp_path / "目录" / "文件.txt"

    resolved = resolve_workspace_path(tmp_path, "目录/文件.txt")

    assert resolved == target.resolve()


@pytest.mark.parametrize("value", ["../outside.txt", "C:/Windows/win.ini"])
def test_rejects_workspace_escape(tmp_path: Path, value: str) -> None:
    with pytest.raises(PathSecurityError):
        resolve_workspace_path(tmp_path, value)


def test_rejects_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    link = workspace / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(PathSecurityError):
        resolve_workspace_path(workspace, "link/secret.txt")

