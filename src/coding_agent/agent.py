from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence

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
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._tool_context = tool_context
        self._session = session
        self._max_steps = max_steps
        self._context_char_budget = context_char_budget
        self._event_sink: EventSink = event_sink or _discard_event
        self._last_fingerprint: str | None = None
        self._repeat_count = 0

    def run(self, task: str) -> RunResult:
        conversation = Conversation(SYSTEM_PROMPT, task, self._context_char_budget)
        self._session.append(
            "started",
            {
                "task": task,
                "workspace": str(self._tool_context.workspace),
                "max_steps": self._max_steps,
            },
        )
        for message in conversation.messages:
            self._persist_message(message)
        return self._execute(conversation)

    def resume(self, messages: list[Message]) -> RunResult:
        conversation = Conversation.from_messages(messages, self._context_char_budget)
        self._session.append("resumed", {"message_count": len(messages)})
        conversation.compact()
        return self._execute(conversation)

    def _execute(self, conversation: Conversation) -> RunResult:
        step = 0
        unrecovered_failure = False
        needs_successful_command = False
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
                    )
                self._persist_message(assistant)
                self._emit(
                    "assistant",
                    {"step": step, "tool_calls": len(turn.tool_calls)},
                )
                if not turn.tool_calls:
                    if unrecovered_failure or needs_successful_command:
                        if needs_successful_command:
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
                    self._session.append(
                        "completed", {"steps": step, "final_text": final_text}
                    )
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
                for call, succeeded in outcomes:
                    if call.name == "run_command":
                        if succeeded and _is_verification_command(call):
                            needs_successful_command = False
                            unrecovered_failure = False
                        elif not succeeded:
                            needs_successful_command = True
                            unrecovered_failure = True
                    elif call.name in {"write_file", "replace_in_file"} and succeeded:
                        needs_successful_command = True
                        unrecovered_failure = False
                    else:
                        unrecovered_failure = not succeeded
                if repeated:
                    return self._terminate(
                        TerminationReason.REPEATED_CALL,
                        "Stopped after three identical consecutive tool calls.",
                        step,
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
            self._session.append("interrupted", {"steps": step})
            self._emit("interrupted", {"steps": step})
            return RunResult(
                TerminationReason.INTERRUPTED,
                "Interrupted by user.",
                step,
                self._session.session_id,
            )

        return self._terminate(
            TerminationReason.MAX_STEPS,
            f"Stopped after reaching the {self._max_steps}-step limit.",
            self._max_steps,
        )

    def _execute_tool_calls(
        self,
        calls: Sequence[ToolCall],
        conversation: Conversation,
        step: int,
    ) -> tuple[bool, tuple[tuple[ToolCall, bool], ...]]:
        repeated = False
        outcomes: list[tuple[ToolCall, bool]] = []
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
            outcomes.append((call, result.ok))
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
                    outcomes.append((remaining, skipped.ok))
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

    def _terminate(self, reason: TerminationReason, text: str, steps: int) -> RunResult:
        self._session.append(
            "failed", {"reason": reason.value, "steps": steps, "message": text}
        )
        self._emit("failed", {"reason": reason.value, "steps": steps})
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


def _is_verification_command(call: ToolCall) -> bool:
    command = call.arguments.get("command")
    if not isinstance(command, str):
        return False
    normalized = command.casefold()
    markers = (
        "pytest",
        "unittest",
        "npm test",
        "pnpm test",
        "yarn test",
        "cargo test",
        "go test",
        "dotnet test",
        "mvn test",
        "gradle test",
        "ruff",
        "pyright",
        "mypy",
    )
    return any(marker in normalized for marker in markers)
