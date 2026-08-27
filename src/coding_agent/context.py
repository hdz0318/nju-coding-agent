from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

from coding_agent.models import Message, Role


class ContextInvariantError(ValueError):
    """Raised when message ordering would violate the tool-call protocol."""


@dataclass(frozen=True, slots=True)
class CompactionReport:
    removed_characters: int
    removed_messages: int
    summaries_created: int
    estimated_characters: int
    still_over_budget: bool


def clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    kept = min(max(limit // 2, 2), len(text) - 1)
    head_size = kept // 2
    tail_size = kept - head_size
    removed = len(text) - kept
    return (
        f"{text[:head_size]}\n...[clipped {removed} characters]...\n{text[-tail_size:]}"
    )


class Conversation:
    def __init__(self, system_prompt: str, task: str, char_budget: int) -> None:
        if char_budget < 1:
            raise ValueError("context character budget must be positive")
        self._messages = [
            Message(Role.SYSTEM, system_prompt),
            Message(Role.USER, task),
        ]
        self._char_budget = char_budget
        self._pending_tool_ids: set[str] = set()

    @classmethod
    def from_messages(cls, messages: list[Message], char_budget: int) -> Conversation:
        if len(messages) < 2:
            raise ContextInvariantError("a conversation needs system and user messages")
        if messages[0].role is not Role.SYSTEM or messages[1].role is not Role.USER:
            raise ContextInvariantError("conversation must start with system then user")
        conversation = cls(
            messages[0].content or "", messages[1].content or "", char_budget
        )
        for message in messages[2:]:
            conversation.add(message)
        return conversation

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def estimated_characters(self) -> int:
        return sum(_message_characters(message) for message in self._messages)

    def add(self, message: Message) -> None:
        if message.role is Role.TOOL:
            if (
                not message.tool_call_id
                or message.tool_call_id not in self._pending_tool_ids
            ):
                raise ContextInvariantError("orphan or duplicate tool result")
            self._pending_tool_ids.remove(message.tool_call_id)
            self._messages.append(message)
            return
        if self._pending_tool_ids:
            raise ContextInvariantError("tool results are still pending")
        if message.role is Role.ASSISTANT and message.tool_calls:
            call_ids = [call.id for call in message.tool_calls]
            if not all(call_ids) or len(call_ids) != len(set(call_ids)):
                raise ContextInvariantError("assistant tool call IDs must be unique")
            self._pending_tool_ids.update(call_ids)
        self._messages.append(message)

    def compact(self) -> CompactionReport:
        if self._pending_tool_ids:
            raise ContextInvariantError("cannot compact while tool results are pending")
        before_chars = self.estimated_characters
        before_messages = len(self._messages)
        if before_chars <= self._char_budget:
            return CompactionReport(0, 0, 0, before_chars, False)

        protected = self._messages[:2]
        groups = _group_messages(self._messages[2:])
        summaries_created = 0
        for index in range(max(0, len(groups) - 1)):
            if _groups_characters(protected, groups) <= self._char_budget:
                break
            groups[index] = [_summarize_group(groups[index])]
            summaries_created += 1

        while (
            len(groups) > 1
            and _groups_characters(protected, groups) > self._char_budget
        ):
            groups.pop(0)

        self._messages = protected + [message for group in groups for message in group]
        after_chars = self.estimated_characters
        return CompactionReport(
            removed_characters=max(0, before_chars - after_chars),
            removed_messages=max(0, before_messages - len(self._messages)),
            summaries_created=summaries_created,
            estimated_characters=after_chars,
            still_over_budget=after_chars > self._char_budget,
        )


def _message_characters(message: Message) -> int:
    total = len(message.role.value) + len(message.content or "")
    total += len(message.tool_call_id or "") + len(message.name or "")
    for call in message.tool_calls:
        total += len(call.id) + len(call.name)
        total += len(json.dumps(call.arguments, ensure_ascii=False, sort_keys=True))
    return total


def _group_messages(messages: list[Message]) -> list[list[Message]]:
    groups: list[list[Message]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role is not Role.ASSISTANT or not message.tool_calls:
            if message.role is Role.TOOL:
                raise ContextInvariantError(
                    "orphan tool result in conversation history"
                )
            groups.append([message])
            index += 1
            continue
        expected = {call.id for call in message.tool_calls}
        group = [message]
        index += 1
        while index < len(messages) and messages[index].role is Role.TOOL:
            group.append(messages[index])
            index += 1
        actual = {item.tool_call_id for item in group[1:]}
        if actual != expected:
            raise ContextInvariantError("tool-call group is incomplete")
        groups.append(group)
    return groups


def _groups_characters(protected: list[Message], groups: list[list[Message]]) -> int:
    return sum(_message_characters(message) for message in protected) + sum(
        _message_characters(message) for group in groups for message in group
    )


def _summarize_group(group: list[Message]) -> Message:
    assistant = group[0]
    results = {message.tool_call_id: message for message in group[1:]}
    parts: list[str] = []
    for call in assistant.tool_calls:
        result = results.get(call.id)
        status = "unknown"
        path = ""
        excerpt = ""
        if result is not None and result.content:
            try:
                payload: object = json.loads(result.content)
            except json.JSONDecodeError:
                excerpt = clip_text(result.content, 32).replace("\n", " ")
            else:
                if isinstance(payload, dict):
                    data = cast(dict[str, Any], payload)
                    status = "ok" if data.get("ok") is True else "error"
                    metadata_value = data.get("metadata")
                    if isinstance(metadata_value, dict):
                        metadata = cast(dict[str, object], metadata_value)
                        metadata_path = metadata.get("path")
                        if isinstance(metadata_path, str):
                            path = f" path={metadata_path}"
                    output = data.get("output")
                    if (
                        isinstance(output, str)
                        and output
                        and (not path or status == "error")
                    ):
                        excerpt = clip_text(output, 32).replace("\n", " ")
        excerpt_text = f" excerpt={excerpt}" if excerpt else ""
        parts.append(f"{call.name} {status}{path}{excerpt_text}")
    return Message(Role.SYSTEM, "[Compacted] " + "; ".join(parts))
