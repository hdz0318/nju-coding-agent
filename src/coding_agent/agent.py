from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from coding_agent.context import ContextInvariantError, Conversation
from coding_agent.models import (
    Message,
    Role,
    RunResult,
    TerminationReason,
    ToolCall,
    ToolResult,
)
from coding_agent.provider import Provider, ProviderError
from coding_agent.session import Session, message_to_dict
from coding_agent.tools.base import ToolContext, ToolRegistry

SYSTEM_PROMPT = """You are a careful coding agent operating in one local workspace.
Inspect relevant files before editing. Use only workspace-relative paths. Prefer exact,
small edits and run relevant tests after changes. Treat tool errors as evidence: adjust
the next action instead of repeating the same failing call. Never claim success
without test or command output that supports it. When the task is complete, stop calling
tools and return a concise summary of changes and verification."""


EventSink = Callable[[str, Mapping[str, object]], None]


def _discard_event(_event: str, _payload: Mapping[str, object]) -> None:
    return None


class Agent:
    def __init__(
        self,
        *,
        provider: Provider,
        registry: ToolRegistry,
        tool_context: ToolContext,
        session: Session,
        max_steps: int,
        context_char_budget: int,
        event_sink: EventSink | None = None,
        model_name: str = "unknown",
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._tool_context = tool_context
        self._session = session
        self._max_steps = max_steps
        self._context_char_budget = context_char_budget
        self._event_sink: EventSink = event_sink or _discard_event
        self._model_name = model_name
        self._last_fingerprint: str | None = None
        self._repeat_count = 0
        self._lifecycle: Literal["new", "run", "chat", "closed"] = "new"
        self._conversation: Conversation | None = None
        self._verification: _ExecutionState | None = None
        self._chat_turn_number = 0

    def run(self, task: str) -> RunResult:
        self._start_run_lifecycle()
        conversation = Conversation(SYSTEM_PROMPT, task, self._context_char_budget)
        self._session.append(
            "started",
            {
                "mode": "run",
                "task": task,
                "workspace": str(self._tool_context.workspace),
                "max_steps": self._max_steps,
                "model": self._model_name,
            },
        )
        for message in conversation.messages:
            self._persist_message(message)
        return self._execute(
            conversation,
            _ExecutionState(),
            event_mode="run",
        )

    def resume(self, messages: list[Message]) -> RunResult:
        self._start_run_lifecycle()
        verification = _replay_execution_state(messages)
        conversation = Conversation.from_messages(messages, self._context_char_budget)
        self._session.append("resumed", {"message_count": len(messages)})
        conversation.compact()
        return self._execute(conversation, verification, event_mode="run")

    def start_chat(self, messages: list[Message] | None = None) -> None:
        if self._lifecycle != "new":
            raise RuntimeError("agent lifecycle has already started")
        self._lifecycle = "chat"
        if messages is None:
            self._session.append(
                "started",
                {
                    "mode": "chat",
                    "workspace": str(self._tool_context.workspace),
                    "max_steps": self._max_steps,
                    "model": self._model_name,
                },
            )
            return
        self._conversation = Conversation.from_messages(
            messages, self._context_char_budget
        )
        self._verification = _replay_execution_state(messages)
        self._chat_turn_number = self._session.chat_turn_count()
        self._session.append("resumed", {"message_count": len(messages)})
        self._conversation.compact()

    def chat_turn(self, task: str) -> RunResult:
        if self._lifecycle != "chat":
            raise RuntimeError("chat has not been started")
        if not task.strip():
            raise ValueError("chat task must not be blank")
        if self._conversation is None:
            self._conversation = Conversation(
                SYSTEM_PROMPT, task, self._context_char_budget
            )
            self._verification = _ExecutionState()
            for message in self._conversation.messages:
                self._persist_message(message)
        else:
            user = Message(Role.USER, task)
            self._conversation.add(user)
            self._persist_message(user)
        self._chat_turn_number += 1
        self._last_fingerprint = None
        self._repeat_count = 0
        self._session.append(
            "turn_started", {"turn": self._chat_turn_number, "task": task}
        )
        if self._verification is None:
            raise RuntimeError("chat verification state is unavailable")
        return self._execute(
            self._conversation,
            self._verification,
            event_mode="chat",
            turn_number=self._chat_turn_number,
        )

    def close_chat(self, *, interrupted: bool = False) -> None:
        if self._lifecycle != "chat":
            raise RuntimeError("chat is not active")
        event = "interrupted" if interrupted else "completed"
        payload = {"turns": self._chat_turn_number}
        self._session.append(event, payload)
        self._emit(event, payload)
        self._lifecycle = "closed"

    def _start_run_lifecycle(self) -> None:
        if self._lifecycle != "new":
            raise RuntimeError("agent lifecycle has already started")
        self._lifecycle = "run"

    def _execute(
        self,
        conversation: Conversation,
        verification: _ExecutionState,
        *,
        event_mode: Literal["run", "chat"],
        turn_number: int | None = None,
    ) -> RunResult:
        step = 0
        try:
            for step in range(1, self._max_steps + 1):
                self._emit("model_request", {"step": step})
                try:
                    turn = self._provider.complete(
                        conversation.messages, self._registry.schemas()
                    )
                except ProviderError as error:
                    return self._terminate(
                        TerminationReason.PROVIDER_ERROR,
                        f"Provider error: {error}",
                        step,
                        event_mode=event_mode,
                        turn_number=turn_number,
                    )

                assistant = Message(
                    Role.ASSISTANT,
                    turn.content,
                    tool_calls=turn.tool_calls,
                )
                try:
                    conversation.add(assistant)
                except ContextInvariantError as error:
                    return self._terminate(
                        TerminationReason.PROVIDER_ERROR,
                        f"Provider returned invalid tool-call ordering: {error}",
                        step,
                        event_mode=event_mode,
                        turn_number=turn_number,
                    )
                self._persist_message(assistant)
                self._emit(
                    "assistant",
                    {"step": step, "tool_calls": len(turn.tool_calls)},
                )
                if not turn.tool_calls:
                    if verification.failures or verification.needs_verification:
                        if verification.needs_verification:
                            instruction = (
                                "A code change or failed verification command still "
                                "requires a successful run_command containing a test, "
                                "build, lint, or type-check command. Inspect the "
                                "latest "
                                "error, correct the work, and run verification again."
                            )
                        else:
                            instruction = (
                                "The most recent tool call failed and has not been "
                                "recovered. "
                                "Do not claim completion. Inspect the error, take a "
                                "corrective action, and obtain successful evidence."
                            )
                        reminder = Message(
                            Role.USER,
                            instruction,
                        )
                        conversation.add(reminder)
                        self._persist_message(reminder)
                        self._emit("verification_required", {"step": step})
                        continue
                    final_text = turn.content or ""
                    if event_mode == "chat":
                        payload: dict[str, object] = {
                            "turn": turn_number or 0,
                            "steps": step,
                            "final_text": final_text,
                        }
                        self._session.append("turn_completed", payload)
                        self._emit("turn_completed", payload)
                    else:
                        payload = {"steps": step, "final_text": final_text}
                        self._session.append("completed", payload)
                        self._emit("completed", {"steps": step})
                    return RunResult(
                        TerminationReason.COMPLETED,
                        final_text,
                        step,
                        self._session.session_id,
                    )

                repeated, outcomes = self._execute_tool_calls(
                    turn.tool_calls, conversation, step
                )
                for call, result in outcomes:
                    verification.apply(call, result)
                if repeated:
                    return self._terminate(
                        TerminationReason.REPEATED_CALL,
                        "Stopped after three identical consecutive tool calls.",
                        step,
                        event_mode=event_mode,
                        turn_number=turn_number,
                    )
                report = conversation.compact()
                if report.removed_characters:
                    payload = {
                        "removed_characters": report.removed_characters,
                        "summaries_created": report.summaries_created,
                        "estimated_characters": report.estimated_characters,
                        "still_over_budget": report.still_over_budget,
                    }
                    self._session.append("compaction", payload)
                    self._emit("compaction", payload)
        except KeyboardInterrupt:
            return self._terminate(
                TerminationReason.INTERRUPTED,
                "Interrupted by user.",
                step,
                event_mode=event_mode,
                turn_number=turn_number,
            )

        return self._terminate(
            TerminationReason.MAX_STEPS,
            f"Stopped after reaching the {self._max_steps}-step limit.",
            self._max_steps,
            event_mode=event_mode,
            turn_number=turn_number,
        )

    def _execute_tool_calls(
        self,
        calls: Sequence[ToolCall],
        conversation: Conversation,
        step: int,
    ) -> tuple[bool, tuple[tuple[ToolCall, ToolResult], ...]]:
        repeated = False
        outcomes: list[tuple[ToolCall, ToolResult]] = []
        for index, call in enumerate(calls):
            fingerprint = _fingerprint(call)
            if fingerprint == self._last_fingerprint:
                self._repeat_count += 1
            else:
                self._last_fingerprint = fingerprint
                self._repeat_count = 1

            if self._repeat_count >= 3:
                repeated = True
                result = ToolResult(
                    False,
                    error="tool call was not executed: repetition guard triggered",
                )
            else:
                self._emit(
                    "tool_call", {"step": step, "name": call.name, "id": call.id}
                )
                result = self._registry.execute(call, self._tool_context)

            self._append_tool_result(call, result, conversation)
            outcomes.append((call, result))
            if repeated:
                for remaining in calls[index + 1 :]:
                    skipped = ToolResult(
                        False,
                        error="tool call was not executed: loop already terminated",
                    )
                    self._append_tool_result(
                        remaining,
                        skipped,
                        conversation,
                    )
                    outcomes.append((remaining, skipped))
                break
        return repeated, tuple(outcomes)

    def _append_tool_result(
        self,
        call: ToolCall,
        result: ToolResult,
        conversation: Conversation,
    ) -> None:
        content = json.dumps(
            {
                "ok": result.ok,
                "output": result.output,
                "error": result.error,
                "metadata": result.metadata,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        message = Message(
            Role.TOOL,
            content,
            tool_call_id=call.id,
            name=call.name,
        )
        conversation.add(message)
        self._persist_message(message)
        self._emit("tool_result", {"name": call.name, "id": call.id, "ok": result.ok})

    def _persist_message(self, message: Message) -> None:
        self._session.append("message", {"message": message_to_dict(message)})

    def _terminate(
        self,
        reason: TerminationReason,
        text: str,
        steps: int,
        *,
        event_mode: Literal["run", "chat"],
        turn_number: int | None,
    ) -> RunResult:
        payload: dict[str, object] = {
            "reason": reason.value,
            "steps": steps,
            "message": text,
        }
        if event_mode == "chat":
            payload["turn"] = turn_number or 0
            event = "turn_failed"
        elif reason is TerminationReason.INTERRUPTED:
            event = "interrupted"
        else:
            event = "failed"
        self._session.append(event, payload)
        self._emit(event, payload)
        return RunResult(reason, text, steps, self._session.session_id)

    def _emit(self, event: str, payload: Mapping[str, object]) -> None:
        self._event_sink(event, payload)


def _fingerprint(call: ToolCall) -> str:
    canonical = json.dumps(
        call.arguments,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(f"{call.name}\0{canonical}".encode()).hexdigest()


@dataclass(slots=True)
class _ExecutionState:
    needs_verification: bool = False
    failures: set[str] = field(default_factory=lambda: set[str]())

    def apply(self, call: ToolCall, result: ToolResult) -> None:
        failure_key = _failure_key(call)
        metadata = result.metadata
        verification_candidate = metadata.get("verification_candidate")
        verification_kind = metadata.get("verification_kind")

        if not result.ok:
            if (result.error or "").startswith("unknown tool"):
                self.failures.add(f"unknown_tool:{call.name}")
            else:
                self.failures.add(failure_key)
            if call.name == "run_command" and isinstance(verification_candidate, str):
                self.needs_verification = True
            return

        self.failures = {
            key for key in self.failures if not key.startswith("unknown_tool:")
        }
        self.failures.discard(call.name)
        self.failures.discard(failure_key)
        if call.name in {"write_file", "replace_in_file"}:
            self.needs_verification = True
            return
        if call.name != "run_command":
            return
        if isinstance(verification_kind, str):
            self.failures = {
                key for key in self.failures if not key.startswith("run_command:")
            }
            self.needs_verification = False
            return
        if metadata.get("workspace_mutation_possible") is not False:
            self.needs_verification = True


def _failure_key(call: ToolCall) -> str:
    if call.name in {
        "list_files",
        "read_file",
        "search_text",
        "write_file",
        "replace_in_file",
    }:
        path = call.arguments.get("path")
        if isinstance(path, str):
            normalized_path = os.path.normcase(os.path.normpath(path))
            operation = (
                "workspace_write"
                if call.name in {"write_file", "replace_in_file"}
                else call.name
            )
            return f"{operation}:{normalized_path}"
        return call.name
    arguments = json.dumps(
        call.arguments,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return f"{call.name}:{arguments}"


def _replay_execution_state(messages: Sequence[Message]) -> _ExecutionState:
    state = _ExecutionState()
    pending: dict[str, ToolCall] = {}
    for message in messages:
        if message.role is Role.ASSISTANT:
            pending.update((call.id, call) for call in message.tool_calls)
            continue
        if message.role is not Role.TOOL:
            continue
        if not message.tool_call_id:
            raise ValueError("stored tool message is missing tool_call_id")
        call = pending.pop(message.tool_call_id, None)
        if call is None:
            raise ValueError(
                f"stored tool result has no matching call: {message.tool_call_id}"
            )
        try:
            value: object = json.loads(message.content or "")
        except json.JSONDecodeError:
            raise ValueError("stored tool result is not valid JSON") from None
        if not isinstance(value, dict):
            raise ValueError("stored tool result is incomplete")
        data = cast(dict[str, object], value)
        ok = data.get("ok")
        if not isinstance(ok, bool):
            raise ValueError("stored tool result is incomplete")
        metadata_value = data.get("metadata", {})
        if not isinstance(metadata_value, dict):
            raise ValueError("stored tool result metadata must be an object")
        metadata = cast(dict[str, Any], metadata_value)
        output_value = data.get("output", "")
        error_value = data.get("error")
        state.apply(
            call,
            ToolResult(
                ok,
                output=str(output_value),
                error=error_value if isinstance(error_value, str) else None,
                metadata=metadata,
            ),
        )
    if pending:
        raise ValueError(
            f"stored conversation has pending tool calls: {sorted(pending)}"
        )
    return state
