from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from coding_agent.models import Message, Role, ToolCall

_SCHEMA_VERSION = 1
_TERMINAL_EVENTS = {"completed", "failed", "interrupted"}
_SECRET_KEY = re.compile(r"api[_-]?key|authorization|token", re.IGNORECASE)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{12,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(
        r"(?:api[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?"
        r"[A-Za-z0-9._~+/-]{12,}",
        re.IGNORECASE,
    ),
)
_SESSION_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class EventLoadResult:
    events: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str
    updated_at: datetime
    event_count: int
    resumable: bool


class Session:
    def __init__(
        self, path: Path, session_id: str, secrets: tuple[str, ...] = ()
    ) -> None:
        self.path = path
        self.session_id = session_id
        self._secrets = tuple(secret for secret in secrets if len(secret) >= 6)

    def append(self, event: str, payload: Mapping[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event,
            "schema_version": _SCHEMA_VERSION,
            "payload": _redact(dict(payload), secrets=self._secrets),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            stream.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stream.flush()
            if event in _TERMINAL_EVENTS:
                os.fsync(stream.fileno())

    def load_events(self) -> EventLoadResult:
        if not self.path.exists():
            return EventLoadResult((), ())
        events: list[dict[str, Any]] = []
        warnings: list[str] = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            try:
                value: object = json.loads(line)
            except json.JSONDecodeError:
                warnings.append(f"ignored corrupt JSON on line {line_number}")
                continue
            if not isinstance(value, dict):
                warnings.append(f"ignored non-object event on line {line_number}")
                continue
            events.append(cast(dict[str, Any], value))
        return EventLoadResult(tuple(events), tuple(warnings))

    def load_messages(self) -> list[Message]:
        messages: list[Message] = []
        for event in self.load_events().events:
            if event.get("event") != "message":
                continue
            payload_value: object = event.get("payload")
            if not isinstance(payload_value, dict):
                continue
            payload = cast(dict[str, object], payload_value)
            message_value = payload.get("message")
            if not isinstance(message_value, dict):
                continue
            messages.append(message_from_dict(cast(dict[str, Any], message_value)))
        return messages

    def is_resumable(self) -> bool:
        names = {event.get("event") for event in self.load_events().events}
        return "message" in names and not bool(names & _TERMINAL_EVENTS)

    def mode(self) -> Literal["run", "chat"]:
        for record in self.load_events().events:
            if record.get("event") != "started":
                continue
            payload = record.get("payload")
            if not isinstance(payload, dict):
                return "run"
            payload_data = cast(dict[str, object], payload)
            if payload_data.get("mode") == "chat":
                return "chat"
            return "run"
        return "run"

    def chat_turn_count(self) -> int:
        return sum(
            record.get("event") == "turn_started"
            for record in self.load_events().events
        )


class SessionStore:
    def __init__(self, workspace: Path, *, secrets: tuple[str, ...] = ()) -> None:
        self.directory = workspace.resolve() / ".coding-agent" / "sessions"
        self._secrets = secrets

    def create(self) -> Session:
        session_id = uuid.uuid4().hex
        return Session(
            self.directory / f"{session_id}.jsonl", session_id, self._secrets
        )

    def open(self, session_id: str) -> Session:
        if _SESSION_ID.fullmatch(session_id) is None:
            raise ValueError("session ID must be 32 lowercase hexadecimal characters")
        path = self.directory / f"{session_id}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"session not found: {session_id}")
        return Session(path, session_id, self._secrets)

    def list_sessions(self) -> list[SessionInfo]:
        if not self.directory.is_dir():
            return []
        infos: list[SessionInfo] = []
        for path in self.directory.glob("*.jsonl"):
            if _SESSION_ID.fullmatch(path.stem) is None:
                continue
            session = Session(path, path.stem, self._secrets)
            events = session.load_events().events
            infos.append(
                SessionInfo(
                    session_id=path.stem,
                    updated_at=datetime.fromtimestamp(path.stat().st_mtime, UTC),
                    event_count=len(events),
                    resumable=session.is_resumable(),
                )
            )
        return sorted(infos, key=lambda item: item.updated_at, reverse=True)


def message_to_dict(message: Message) -> dict[str, Any]:
    return {
        "role": message.role.value,
        "content": message.content,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ],
        "tool_call_id": message.tool_call_id,
        "name": message.name,
    }


def message_from_dict(value: Mapping[str, Any]) -> Message:
    role_value = value.get("role")
    content = value.get("content")
    if not isinstance(role_value, str):
        raise ValueError("stored message role is missing")
    try:
        role = Role(role_value)
    except ValueError:
        raise ValueError(f"stored message role is invalid: {role_value}") from None
    if content is not None and not isinstance(content, str):
        raise ValueError("stored message content must be text or null")

    calls_value = value.get("tool_calls", [])
    if not isinstance(calls_value, list):
        raise ValueError("stored tool_calls must be an array")
    calls: list[ToolCall] = []
    for call_value in cast(list[object], calls_value):
        if not isinstance(call_value, dict):
            raise ValueError("stored tool call must be an object")
        call = cast(dict[str, object], call_value)
        call_id = call.get("id")
        name = call.get("name")
        arguments = call.get("arguments")
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(arguments, dict)
        ):
            raise ValueError("stored tool call is incomplete")
        calls.append(ToolCall(call_id, name, cast(dict[str, Any], arguments)))

    tool_call_id = value.get("tool_call_id")
    name = value.get("name")
    if tool_call_id is not None and not isinstance(tool_call_id, str):
        raise ValueError("stored tool_call_id must be text or null")
    if name is not None and not isinstance(name, str):
        raise ValueError("stored message name must be text or null")
    return Message(
        role=role,
        content=content,
        tool_calls=tuple(calls),
        tool_call_id=tool_call_id,
        name=name,
    )


def _redact(
    value: object,
    key: str | None = None,
    *,
    secrets: tuple[str, ...] = (),
) -> object:
    if key is not None and _SECRET_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        items = cast(dict[object, object], value).items()
        return {
            str(item_key): _redact(item, str(item_key), secrets=secrets)
            for item_key, item in items
        }
    if isinstance(value, list):
        return [_redact(item, secrets=secrets) for item in cast(list[object], value)]
    if isinstance(value, tuple):
        return [
            _redact(item, secrets=secrets) for item in cast(tuple[object, ...], value)
        ]
    if isinstance(value, str):
        redacted = value
        for secret in secrets:
            redacted = redacted.replace(secret, "[REDACTED]")
        for pattern in _SECRET_VALUE_PATTERNS:
            redacted = pattern.sub("[REDACTED]", redacted)
        return redacted
    return value
