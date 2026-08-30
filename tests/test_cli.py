from __future__ import annotations

import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from coding_agent.cli import _normalize_argv, main
from coding_agent.config import Config
from coding_agent.models import AssistantTurn, Message, Role, ToolCall
from coding_agent.provider import ProviderError
from coding_agent.session import SessionStore, message_to_dict


class FakeProvider:
    def __init__(self, turns: list[AssistantTurn | BaseException]) -> None:
        self.turns = turns
        self.observed_messages: list[tuple[Message, ...]] = []

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> AssistantTurn:
        del tools
        self.observed_messages.append(tuple(messages))
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        return turn


def output_console() -> tuple[Console, io.StringIO]:
    stream = io.StringIO()
    return Console(file=stream, color_system=None, force_terminal=False), stream


def test_empty_argv_selects_chat() -> None:
    assert _normalize_argv([]) == ["chat"]


def test_root_runtime_options_select_chat() -> None:
    assert _normalize_argv(["--workspace", "中文项目", "--max-steps", "7"]) == [
        "chat",
        "--workspace",
        "中文项目",
        "--max-steps",
        "7",
    ]


def test_help_and_existing_subcommands_are_not_rewritten() -> None:
    assert _normalize_argv(["--help"]) == ["--help"]
    assert _normalize_argv(["run", "task"]) == ["run", "task"]
    assert _normalize_argv(["chat"]) == ["chat"]
    assert _normalize_argv(["sessions"]) == ["sessions"]
    assert _normalize_argv(["resume", "a" * 32]) == ["resume", "a" * 32]


def test_help_exits_zero_without_api_key(capsys: Any) -> None:
    code = main(["--help"], environ={})

    assert code == 0
    assert "coding-agent" in capsys.readouterr().out


def test_bare_run_suggests_default_interactive_mode(capsys: Any) -> None:
    code = main(["run"], environ={})

    assert code == 2
    captured = capsys.readouterr()
    assert "coding-agent for interactive mode" in captured.out + captured.err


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


def test_default_chat_uses_cwd_one_session_and_complete_followup_history(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    console, stream = output_console()
    provider = FakeProvider(
        [
            AssistantTurn(
                None,
                (ToolCall("1", "list_files", {"path": ".", "depth": 1}),),
            ),
            AssistantTurn("first done", ()),
            AssistantTurn("second done", ()),
        ]
    )
    answers = iter(["检查项目", "继续", "/exit"])
    received: list[Config] = []

    def provider_factory(config: Config) -> FakeProvider:
        received.append(config)
        return provider

    code = main(
        [],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=provider_factory,
        console=console,
        input_fn=lambda _prompt: next(answers),
    )

    assert code == 0
    assert received[0].workspace == tmp_path.resolve()
    assert "Workspace:" in stream.getvalue()
    files = list((tmp_path / ".coding-agent" / "sessions").glob("*.jsonl"))
    assert len(files) == 1
    assert [message.role for message in provider.observed_messages[2]] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.USER,
    ]
    events = [
        json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events].count("completed") == 1


@pytest.mark.parametrize("inputs", [["", "/exit"], []])
def test_chat_exit_paths_do_not_call_provider(
    tmp_path: Path, inputs: list[str]
) -> None:
    console, _stream = output_console()
    provider = FakeProvider([AssistantTurn("unused", ())])
    answers = iter(inputs)

    def read(_prompt: str) -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    code = main(
        ["--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
        input_fn=read,
    )

    assert code == 0
    assert provider.observed_messages == []


def test_prompt_interrupt_records_terminal_interrupted_event(tmp_path: Path) -> None:
    console, _stream = output_console()
    provider = FakeProvider([AssistantTurn("unused", ())])

    def interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    code = main(
        ["chat", "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
        input_fn=interrupt,
    )

    assert code == 130
    assert provider.observed_messages == []
    files = list((tmp_path / ".coding-agent" / "sessions").glob("*.jsonl"))
    events = [
        json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["event"] == "interrupted"


def test_provider_failure_only_ends_current_chat_turn(tmp_path: Path) -> None:
    console, stream = output_console()
    provider = FakeProvider([ProviderError("offline"), AssistantTurn("ok", ())])
    answers = iter(["first", "retry", "/exit"])

    code = main(
        ["chat", "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
        input_fn=lambda _prompt: next(answers),
    )

    assert code == 0
    assert "offline" in stream.getvalue()
    assert "ok" in stream.getvalue()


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


def test_legacy_run_resume_requests_model_immediately(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    for message in [Message(Role.SYSTEM, "rules"), Message(Role.USER, "task")]:
        session.append("message", {"message": message_to_dict(message)})
    console, stream = output_console()
    provider = FakeProvider([AssistantTurn("resumed", ())])

    code = main(
        ["resume", session.session_id, "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
    )

    assert code == 0
    assert len(provider.observed_messages) == 1
    assert "resumed" in stream.getvalue()


def test_chat_resume_waits_for_new_input_before_requesting_model(
    tmp_path: Path,
) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"mode": "chat"})
    for message in [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "first"),
        Message(Role.ASSISTANT, "done"),
    ]:
        session.append("message", {"message": message_to_dict(message)})
    session.append("turn_started", {"turn": 1, "task": "first"})
    session.append("turn_completed", {"turn": 1, "steps": 1})
    console, _stream = output_console()
    provider = FakeProvider([AssistantTurn("unsolicited", ())])

    code = main(
        ["resume", session.session_id, "--workspace", str(tmp_path)],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
        input_fn=lambda _prompt: "/exit",
    )

    assert code == 0
    assert provider.observed_messages == []
