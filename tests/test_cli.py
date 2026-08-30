from __future__ import annotations

import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

from coding_agent.cli import main
from coding_agent.config import Config
from coding_agent.models import AssistantTurn, Message, Role, ToolCall
from coding_agent.provider import ProviderError
from coding_agent.session import SessionStore, message_to_dict


class FakeProvider:
    def __init__(self, turns: list[AssistantTurn | BaseException]) -> None:
        self.turns = turns

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn:
        del messages, tools
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        return turn


def output_console() -> tuple[Console, io.StringIO]:
    stream = io.StringIO()
    return Console(file=stream, color_system=None, force_terminal=False), stream


def test_help_exits_zero_without_api_key(capsys: Any) -> None:
    code = main(["--help"], environ={})

    assert code == 0
    assert "coding-agent" in capsys.readouterr().out


def test_run_requires_api_key(tmp_path: Path) -> None:
    console, stream = output_console()

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        environ={},
        console=console,
    )

    assert code == 2
    assert "CODING_AGENT_API_KEY" in stream.getvalue()


def test_run_loads_coding_agent_values_from_current_directory_dotenv(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CODING_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("CODING_AGENT_BASE_URL", raising=False)
    monkeypatch.delenv("CODING_AGENT_MODEL", raising=False)
    (tmp_path / ".env").write_text(
        "CODING_AGENT_API_KEY=file-secret\n"
        "CODING_AGENT_BASE_URL=https://example.test/v1\n"
        "CODING_AGENT_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    console, stream = output_console()
    provider = FakeProvider([AssistantTurn("loaded", ())])

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 0
    assert "loaded" in stream.getvalue()


def test_process_environment_overrides_dotenv_without_exporting_other_values(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODING_AGENT_API_KEY", "process-secret")
    monkeypatch.delenv("CODING_AGENT_BASE_URL", raising=False)
    monkeypatch.delenv("CODING_AGENT_MODEL", raising=False)
    monkeypatch.delenv("UNRELATED_PROJECT_SECRET", raising=False)
    (tmp_path / ".env").write_text(
        "CODING_AGENT_API_KEY=file-secret\n"
        "CODING_AGENT_BASE_URL=https://example.test/v1\n"
        "CODING_AGENT_MODEL=dotenv-model\n"
        "UNRELATED_PROJECT_SECRET=must-not-be-exported\n",
        encoding="utf-8",
    )
    console, _stream = output_console()
    provider = FakeProvider([AssistantTurn("loaded", ())])
    received: list[Config] = []

    def provider_factory(config: Config) -> FakeProvider:
        received.append(config)
        return provider

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        provider_factory=provider_factory,
        console=console,
    )

    assert code == 0
    assert received[0].api_key == "process-secret"
    assert received[0].base_url == "https://example.test/v1"
    assert received[0].model == "dotenv-model"
    assert "UNRELATED_PROJECT_SECRET" not in os.environ


def test_completed_run_exits_zero_and_prints_result(tmp_path: Path) -> None:
    console, stream = output_console()
    provider = FakeProvider([AssistantTurn("all done", ())])

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 0
    assert "all done" in stream.getvalue()


def test_completed_run_replaces_characters_unsupported_by_output_encoding(
    tmp_path: Path,
) -> None:
    raw = io.BytesIO()
    text_stream = io.TextIOWrapper(raw, encoding="gbk")
    console = Console(file=text_stream, color_system=None, force_terminal=False)
    provider = FakeProvider([AssistantTurn("✅ 修复完成", ())])

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )
    text_stream.flush()

    assert code == 0
    assert "修复完成" in raw.getvalue().decode("gbk")


def test_tool_event_escapes_rich_markup_in_dynamic_name(tmp_path: Path) -> None:
    console, stream = output_console()
    provider = FakeProvider([AssistantTurn(None, (ToolCall("1", "[/oops]", {}),))])

    code = main(
        ["run", "work", "--workspace", str(tmp_path), "--max-steps", "1"],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 3
    assert "[/oops]" in stream.getvalue()


def test_tool_event_replaces_unencodable_dynamic_name(tmp_path: Path) -> None:
    raw = io.BytesIO()
    text_stream = io.TextIOWrapper(raw, encoding="gbk")
    console = Console(file=text_stream, color_system=None, force_terminal=False)
    provider = FakeProvider([AssistantTurn(None, (ToolCall("1", "✅", {}),))])

    code = main(
        ["run", "work", "--workspace", str(tmp_path), "--max-steps", "1"],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )
    text_stream.flush()

    assert code == 3
    assert "tool" in raw.getvalue().decode("gbk")


def test_workspace_error_does_not_parse_path_as_markup(tmp_path: Path) -> None:
    workspace = tmp_path / "[bold]"
    console, stream = output_console()

    code = main(
        ["run", "work", "--workspace", str(workspace)],
        environ={},
        console=console,
    )

    assert code == 2
    assert "[bold]" in stream.getvalue()


def test_step_limit_exits_three(tmp_path: Path) -> None:
    console, _stream = output_console()
    provider = FakeProvider(
        [AssistantTurn(None, (ToolCall("1", "list_files", {"path": ".", "depth": 1}),))]
    )

    code = main(
        ["run", "loop", "--workspace", str(tmp_path), "--max-steps", "1"],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 3


def test_provider_failure_exits_four(tmp_path: Path) -> None:
    console, stream = output_console()
    provider = FakeProvider([ProviderError("offline")])

    code = main(
        ["run", "work", "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 4
    assert "offline" in stream.getvalue()


def test_unicode_workspace_reaches_provider(tmp_path: Path) -> None:
    workspace = tmp_path / "中文项目"
    workspace.mkdir()
    console, _stream = output_console()
    provider = FakeProvider([AssistantTurn("完成", ())])

    code = main(
        ["run", "任务", "--workspace", str(workspace)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 0
    assert (workspace / ".coding-agent" / "sessions").is_dir()


def test_sessions_command_does_not_require_api_key(tmp_path: Path) -> None:
    console, stream = output_console()

    code = main(
        ["sessions", "--workspace", str(tmp_path)],
        environ={},
        console=console,
    )

    assert code == 0
    assert "No sessions" in stream.getvalue()


def test_resume_rejects_terminal_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    session.append("message", {"message": message_to_dict(Message(Role.SYSTEM, "s"))})
    session.append("message", {"message": message_to_dict(Message(Role.USER, "u"))})
    session.append("completed", {"steps": 1})
    console, stream = output_console()

    code = main(
        ["resume", session.session_id, "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: FakeProvider([AssistantTurn("bad", ())]),
        console=console,
    )

    assert code == 2
    assert "not resumable" in stream.getvalue().lower()


def test_resume_reports_incomplete_tool_group_without_traceback(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "task"),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("pending", "read_file", {"path": "a.py"}),),
        ),
    ]
    for message in messages:
        session.append("message", {"message": message_to_dict(message)})
    console, stream = output_console()

    code = main(
        ["resume", session.session_id, "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: FakeProvider([AssistantTurn("bad", ())]),
        console=console,
    )

    assert code == 2
    assert "cannot resume session" in stream.getvalue().lower()
    assert "pending" in stream.getvalue().lower()
