from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from dotenv import dotenv_values

ApprovalMode = Literal["ask", "auto"]
_CONFIG_ENVIRONMENT_NAMES = frozenset(
    {
        "CODING_AGENT_API_KEY",
        "CODING_AGENT_BASE_URL",
        "CODING_AGENT_MODEL",
    }
)


class ConfigError(ValueError):
    """Raised when runtime configuration is missing or invalid."""


def load_config_environment(
    environ: Mapping[str, str], dotenv_path: Path
) -> dict[str, str]:
    """Merge allowlisted dotenv values under the existing process environment."""
    merged: dict[str, str] = {}
    if dotenv_path.is_file():
        file_values = dotenv_values(dotenv_path, interpolate=False)
        merged.update(
            {
                name: value
                for name, value in file_values.items()
                if name in _CONFIG_ENVIRONMENT_NAMES and value is not None
            }
        )
    merged.update(environ)
    return merged


@dataclass(frozen=True, slots=True)
class Config:
    workspace: Path
    api_key: str = field(repr=False)
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4.1-mini"
    max_steps: int = 30
    context_char_budget: int = 120_000
    command_timeout: int = 120
    approval_mode: ApprovalMode = "ask"

    @classmethod
    def from_env(
        cls,
        *,
        workspace: Path,
        environ: Mapping[str, str] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_steps: int = 30,
        context_char_budget: int = 120_000,
        command_timeout: int = 120,
        approval_mode: str = "ask",
    ) -> Config:
        source = os.environ if environ is None else environ
        resolved_workspace = workspace.expanduser().resolve()
        if not resolved_workspace.is_dir():
            raise ConfigError(f"workspace is not an existing directory: {workspace}")

        resolved_key = (api_key or source.get("CODING_AGENT_API_KEY", "")).strip()
        if not resolved_key:
            raise ConfigError("CODING_AGENT_API_KEY is required")

        resolved_url = (
            (
                base_url
                or source.get("CODING_AGENT_BASE_URL")
                or "https://api.openai.com/v1"
            )
            .strip()
            .rstrip("/")
        )
        resolved_model = (
            model or source.get("CODING_AGENT_MODEL") or "gpt-4.1-mini"
        ).strip()
        if not resolved_url:
            raise ConfigError("base URL must not be empty")
        if not resolved_model:
            raise ConfigError("model must not be empty")
        if approval_mode not in {"ask", "auto"}:
            raise ConfigError("approval mode must be 'ask' or 'auto'")
        if max_steps < 1:
            raise ConfigError("max steps must be at least 1")
        if context_char_budget < 1_000:
            raise ConfigError("context character budget must be at least 1000")
        if command_timeout < 1:
            raise ConfigError("command timeout must be at least 1 second")

        return cls(
            workspace=resolved_workspace,
            api_key=resolved_key,
            base_url=resolved_url,
            model=resolved_model,
            max_steps=max_steps,
            context_char_budget=context_char_budget,
            command_timeout=command_timeout,
            approval_mode=cast(ApprovalMode, approval_mode),
        )
