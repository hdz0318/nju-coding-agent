from __future__ import annotations

import json
from pathlib import Path

from coding_agent.models import Message, Role, ToolCall
from coding_agent.session import SessionStore, message_to_dict


def test_session_appends_valid_unicode_jsonl(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()

    session.append("configuration", {"workspace": "中文项目"})
    session.append("note", {"text": "执行完成"})

    lines = session.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["payload"]["workspace"] == "中文项目"
    assert json.loads(lines[1])["payload"]["text"] == "执行完成"


def test_session_recursively_redacts_secrets(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()

    session.append(
        "configuration",
        {
            "api_key": "secret-1",
            "headers": {"Authorization": "Bearer secret-2"},
            "access_token": "secret-3",
            "model": "visible",
        },
    )

    stored = session.path.read_text(encoding="utf-8")
    assert "secret-1" not in stored
    assert "secret-2" not in stored
    assert "secret-3" not in stored
    assert stored.count("[REDACTED]") == 3
    assert "visible" in stored


def test_session_redacts_configured_secret_from_message_content(tmp_path: Path) -> None:
    session = SessionStore(tmp_path, secrets=("plain-secret-value",)).create()

    session.append(
        "message",
        {
            "message": {
                "role": "tool",
                "content": (
                    "output contained plain-secret-value and Bearer abcdefghijklmnop"
                ),
            }
        },
    )

    stored = session.path.read_text(encoding="utf-8")
    assert "plain-secret-value" not in stored
    assert "abcdefghijklmnop" not in stored
    assert stored.count("[REDACTED]") >= 2


def test_session_reconstructs_messages_with_tool_calls(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(
            Role.ASSISTANT,
            None,
            tool_calls=(ToolCall("call-1", "read_file", {"path": "a.py"}),),
        ),
        Message(Role.TOOL, "result", tool_call_id="call-1", name="read_file"),
    ]
    for message in messages:
        session.append("message", {"message": message_to_dict(message)})

    loaded = session.load_messages()

    assert loaded == messages


def test_corrupt_final_line_preserves_prior_events(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    session.append("note", {"index": 1})
    with session.path.open("a", encoding="utf-8", newline="") as stream:
        stream.write("{broken")

    loaded = session.load_events()

    assert len(loaded.events) == 1
    assert loaded.events[0]["event"] == "note"
    assert loaded.warnings == ("ignored corrupt JSON on line 2",)


def test_session_listing_marks_only_unfinished_runs_resumable(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    unfinished = store.create()
    unfinished.append("message", {"message": message_to_dict(Message(Role.USER, "go"))})
    finished = store.create()
    finished.append("message", {"message": message_to_dict(Message(Role.USER, "done"))})
    finished.append("completed", {"steps": 1})

    infos = {info.session_id: info for info in store.list_sessions()}

    assert infos[unfinished.session_id].resumable
    assert not infos[finished.session_id].resumable


def test_old_session_without_mode_defaults_to_run(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"task": "legacy"})

    assert session.mode() == "run"


def test_chat_session_reports_mode_and_completed_turn_count(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"mode": "chat"})
    session.append("turn_started", {"turn": 1, "task": "first"})
    session.append("turn_completed", {"turn": 1, "steps": 1})
    session.append("turn_started", {"turn": 2, "task": "second"})

    assert session.mode() == "chat"
    assert session.chat_turn_count() == 2


def test_unknown_stored_mode_is_treated_as_run(tmp_path: Path) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"mode": "future-mode"})

    assert session.mode() == "run"


def test_store_rejects_invalid_session_identifier(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    try:
        store.open("../escape")
    except ValueError as error:
        assert "session ID" in str(error)
    else:
        raise AssertionError("invalid session ID was accepted")
