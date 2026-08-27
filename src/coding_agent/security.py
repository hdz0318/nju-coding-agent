from __future__ import annotations

import os
from pathlib import Path


class PathSecurityError(ValueError):
    """Raised when a model-supplied path leaves the configured workspace."""


_SENSITIVE_DIRECTORIES = {
    ".git",
    ".coding-agent",
    ".venv",
    ".venv-verify",
    ".worktrees",
}


def resolve_workspace_path(workspace: Path, supplied: str) -> Path:
    base = workspace.expanduser().resolve()
    if not base.is_dir():
        raise PathSecurityError("configured workspace is not a directory")
    if not supplied or "\x00" in supplied:
        raise PathSecurityError("path must be a non-empty relative path")

    relative = Path(supplied)
    if relative.is_absolute():
        raise PathSecurityError(f"path is outside the workspace: {supplied}")
    normalized_parts = [part.casefold() for part in relative.parts]
    filename = normalized_parts[-1] if normalized_parts else ""
    if any(part in _SENSITIVE_DIRECTORIES for part in normalized_parts) or (
        filename.startswith(".env") and filename != ".env.example"
    ):
        raise PathSecurityError(f"path targets sensitive workspace data: {supplied}")
    try:
        target = (base / relative).resolve(strict=False)
        common = Path(os.path.commonpath((str(base), str(target))))
    except (OSError, ValueError):
        raise PathSecurityError(f"path cannot be resolved safely: {supplied}") from None
    if os.path.normcase(str(common)) != os.path.normcase(str(base)):
        raise PathSecurityError(f"path is outside the workspace: {supplied}")
    return target
