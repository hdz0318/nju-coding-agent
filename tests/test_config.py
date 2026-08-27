from pathlib import Path

import pytest

from coding_agent.config import Config, ConfigError


def test_config_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODING_AGENT_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="CODING_AGENT_API_KEY"):
        Config.from_env(workspace=Path.cwd())


def test_config_accepts_unicode_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "中文项目"
    workspace.mkdir()
    monkeypatch.setenv("CODING_AGENT_API_KEY", "secret")

    config = Config.from_env(workspace=workspace)

    assert config.workspace == workspace.resolve()


def test_config_rejects_missing_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODING_AGENT_API_KEY", "secret")

    with pytest.raises(ConfigError, match="workspace"):
        Config.from_env(workspace=tmp_path / "missing")


def test_config_reads_and_normalizes_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODING_AGENT_API_KEY", " secret ")
    monkeypatch.setenv("CODING_AGENT_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("CODING_AGENT_MODEL", "example-model")

    config = Config.from_env(workspace=tmp_path)

    assert config.api_key == "secret"
    assert config.base_url == "https://example.test/v1"
    assert config.model == "example-model"
    assert config.max_steps == 30
    assert config.context_char_budget == 120_000
    assert config.command_timeout == 120
    assert config.approval_mode == "ask"


def test_config_rejects_invalid_approval_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODING_AGENT_API_KEY", "secret")

    with pytest.raises(ConfigError, match="approval mode"):
        Config.from_env(workspace=tmp_path, approval_mode="unsafe")
