# Continuous Chat and Default Interactive CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `coding-agent` open one continuous current-directory coding conversation by default while preserving the existing one-shot `run` workflow and saved-session compatibility.

**Architecture:** `Agent` will own the retained `Conversation`, verification state, repetition state, and chat turn number for one interactive process, while one shared execution loop serves both run and chat event policies. `Session` will expose backward-compatible run/chat metadata, and `cli.py` will normalize root arguments, create one chat session, and dispatch resumed chat sessions into the same prompt loop.

**Tech Stack:** Python 3.11, argparse, Rich, dataclasses, JSONL sessions, pytest, Ruff, Pyright, Hatch/uv wheel builds

**Spec:** `docs/superpowers/specs/2026-08-30-continuous-chat-design.md`

## Global Constraints

- `coding-agent` and root-level runtime options enter interactive chat; `coding-agent run <task>`, `coding-agent chat`, `coding-agent sessions`, and `coding-agent resume <id>` remain supported.
- The default workspace is the process current directory and is resolved once when the command starts.
- One interactive process uses one Provider, Agent, Conversation, Session ID, JSONL file, tool-result history, and verification state.
- `max_steps` and identical-call repetition accounting reset for each user turn; verification debt survives abnormal turns.
- Old sessions without a `mode` field are run sessions; chat resume waits for new input and never makes an unsolicited provider request.
- `/exit` and EOF complete a chat, prompt-level Ctrl+C interrupts it, and provider/step/repetition/active-turn interrupts fail only the current turn.
- Existing safety policy, context invariants, redaction, provider behavior, one-shot exit codes, and packaging behavior must not regress.
- No full-screen TUI, token streaming, multiline editor, history editor, `/clear`, `/new`, fallback model, or protocol repair is added.
- Every behavior change follows red-green-refactor TDD, and final claims require fresh full verification output.

---

### Task 0: Preserve and Verify the Existing Approved Baseline

**Files:**
- Verify: `README.md`
- Verify: `README.txt`
- Verify: `pyproject.toml`
- Verify: `src/coding_agent/cli.py`
- Verify: `src/coding_agent/config.py`
- Verify: `src/coding_agent/dsml.py`
- Verify: `src/coding_agent/provider.py`
- Verify: `src/coding_agent/tools/command.py`
- Verify: `src/coding_agent/tools/search.py`
- Verify: `tests/test_cli.py`
- Verify: `tests/test_config.py`
- Verify: `tests/test_provider.py`
- Verify: `tests/tools/test_command.py`
- Verify: `tests/tools/test_search.py`
- Verify: `uv.lock`

**Interfaces:**
- Consumes: the already approved `.env`, OpenRouter/DSML, transport-error, command safety, search fallback, and pytest-path changes present before this feature.
- Produces: one independently verified baseline commit that the chat implementation can build on without mixing unrelated diffs.

- [ ] **Step 1: Audit the exact pre-feature diff**

Run: `git diff --check; git diff --stat; git status --short`

Expected: no whitespace errors; only the approved baseline files listed above plus this already committed design/plan history are present.

- [ ] **Step 2: Run the baseline deterministic suite**

Run: `pytest -q`

Expected: all collected tests pass with exit code 0 before continuous-chat production code is changed.

- [ ] **Step 3: Run baseline static checks**

Run: `ruff format --check src tests scripts; ruff check src tests scripts; pyright --pythonpath .\.venv\Scripts\python.exe src`

Expected: all three commands exit 0.

- [ ] **Step 4: Commit only the approved baseline changes**

```powershell
git add README.md README.txt pyproject.toml src/coding_agent/cli.py src/coding_agent/config.py src/coding_agent/dsml.py src/coding_agent/provider.py src/coding_agent/tools/command.py src/coding_agent/tools/search.py tests/test_cli.py tests/test_config.py tests/test_provider.py tests/tools/test_command.py tests/tools/test_search.py uv.lock
git commit -m "fix: harden OpenRouter provider integration"
```

Expected: the baseline changes are isolated from all continuous-chat commits.

### Task 1: Add Backward-Compatible Session Mode Metadata

**Files:**
- Modify: `src/coding_agent/session.py`
- Test: `tests/test_session.py`

**Interfaces:**
- Consumes: existing `Session.load_events() -> EventLoadResult` and the terminal event set.
- Produces: `Session.mode() -> Literal["run", "chat"]` and `Session.chat_turn_count() -> int` for Agent and CLI resume dispatch.

- [ ] **Step 1: Write failing mode and turn-count tests**

Append to `tests/test_session.py`:

```python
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
```

- [ ] **Step 2: Run the new tests and observe the missing API**

Run: `pytest tests/test_session.py::test_old_session_without_mode_defaults_to_run tests/test_session.py::test_chat_session_reports_mode_and_completed_turn_count tests/test_session.py::test_unknown_stored_mode_is_treated_as_run -q`

Expected: FAIL because `Session` has no `mode` or `chat_turn_count` methods.

- [ ] **Step 3: Implement literal, first-started-event mode parsing**

Add `Literal` to the typing imports and add these methods to `Session`:

```python
    def mode(self) -> Literal["run", "chat"]:
        for record in self.load_events().events:
            if record.get("event") != "started":
                continue
            payload = record.get("payload")
            if isinstance(payload, dict) and payload.get("mode") == "chat":
                return "chat"
            return "run"
        return "run"

    def chat_turn_count(self) -> int:
        return sum(
            record.get("event") == "turn_started"
            for record in self.load_events().events
        )
```

- [ ] **Step 4: Run the session tests**

Run: `pytest tests/test_session.py -q`

Expected: all session tests pass.

- [ ] **Step 5: Commit the session metadata behavior**

```powershell
git add src/coding_agent/session.py tests/test_session.py
git commit -m "feat: record interactive session mode"
```

### Task 2: Give Agent a Continuous Chat Lifecycle

**Files:**
- Modify: `src/coding_agent/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `Conversation`, `_ExecutionState`, `_replay_execution_state`, `Session.mode()`, and `Session.chat_turn_count()`.
- Produces: `Agent.start_chat(messages: list[Message] | None = None) -> None`, `Agent.chat_turn(task: str) -> RunResult`, and `Agent.close_chat(*, interrupted: bool = False) -> None`.
- Produces: shared `_execute(conversation: Conversation, verification: _ExecutionState, *, event_mode: Literal["run", "chat"], turn_number: int | None = None) -> RunResult` without duplicated provider/tool loops.

- [ ] **Step 1: Write a failing retained-history and event-lifecycle test**

Append to `tests/test_agent.py`:

```python
def test_chat_turns_share_complete_history_and_one_terminal_event(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "echo", {"text": "first"}),)),
            AssistantTurn("first done", ()),
            AssistantTurn("second done", ()),
        ]
    )
    session = SessionStore(tmp_path).create()
    agent = Agent(
        provider=provider,
        registry=ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=session,
        max_steps=3,
        context_char_budget=10_000,
    )

    agent.start_chat()
    first = agent.chat_turn("第一轮")
    second = agent.chat_turn("继续")
    agent.close_chat()

    second_request = provider.observed_messages[2]
    assert first.reason is TerminationReason.COMPLETED
    assert second.reason is TerminationReason.COMPLETED
    assert [message.role for message in second_request] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.USER,
    ]
    assert second_request[-1].content == "继续"
    events = session.load_events().events
    assert events[0]["payload"]["mode"] == "chat"
    assert [event["event"] for event in events].count("turn_completed") == 2
    assert [event["event"] for event in events].count("completed") == 1
```

- [ ] **Step 2: Run the retained-history test and observe the missing lifecycle**

Run: `pytest tests/test_agent.py::test_chat_turns_share_complete_history_and_one_terminal_event -q`

Expected: FAIL because `Agent.start_chat`, `Agent.chat_turn`, and `Agent.close_chat` do not exist.

- [ ] **Step 3: Add lifecycle state and use the existing loop as one shared turn engine**

Add `Literal` to the typing imports. Initialize:

```python
        self._lifecycle: Literal["new", "run", "chat", "closed"] = "new"
        self._conversation: Conversation | None = None
        self._verification: _ExecutionState | None = None
        self._chat_turn_number = 0
```

Implement the public lifecycle:

```python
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
        assert self._verification is not None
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
        self._session.append(event, {"turns": self._chat_turn_number})
        self._emit(event, {"turns": self._chat_turn_number})
        self._lifecycle = "closed"
```

Refactor `run`, `resume`, `_execute`, and `_terminate` so run uses terminal `completed`/`failed`/`interrupted`, chat uses `turn_completed`/`turn_failed`, and both execute the same loop. Add `"mode": "run"` to the one-shot `started` payload. Preserve `RunResult` values and one-shot CLI exit-code semantics.

- [ ] **Step 4: Run the retained-history test and existing Agent suite**

Run: `pytest tests/test_agent.py::test_chat_turns_share_complete_history_and_one_terminal_event -q; pytest tests/test_agent.py -q`

Expected: the new test and every pre-existing Agent test pass.

- [ ] **Step 5: Add lifecycle misuse tests**

Append to `tests/test_agent.py`:

```python
def test_agent_rejects_mixed_or_duplicate_lifecycles(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, ScriptedProvider([AssistantTurn("unused", ())]))

    with pytest.raises(RuntimeError, match="not been started"):
        agent.chat_turn("early")
    agent.start_chat()
    with pytest.raises(RuntimeError, match="already started"):
        agent.start_chat()
    with pytest.raises(RuntimeError, match="already started"):
        agent.run("one shot")
    agent.close_chat()
    with pytest.raises(RuntimeError, match="not active"):
        agent.close_chat()


def test_chat_rejects_blank_task_without_provider_request(tmp_path: Path) -> None:
    provider = ScriptedProvider([AssistantTurn("unused", ())])
    agent = make_agent(tmp_path, provider)
    agent.start_chat()

    with pytest.raises(ValueError, match="must not be blank"):
        agent.chat_turn("   ")

    assert provider.observed_messages == []
```

Add `import pytest` to the test module.

- [ ] **Step 6: Run misuse tests and implement guards until green**

Run: `pytest tests/test_agent.py::test_agent_rejects_mixed_or_duplicate_lifecycles tests/test_agent.py::test_chat_rejects_blank_task_without_provider_request -q`

Expected before guard completion: FAIL on the first unguarded lifecycle path. Expected after minimal guard implementation: both pass.

- [ ] **Step 7: Commit the core chat lifecycle**

```powershell
git add src/coding_agent/agent.py tests/test_agent.py
git commit -m "feat: retain agent state across chat turns"
```

### Task 3: Protect Per-Turn Limits and Cross-Turn Verification State

**Files:**
- Modify: `src/coding_agent/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: the Task 2 lifecycle and shared `_ExecutionState` object.
- Produces: per-turn `max_steps` and repetition counters, failure-tolerant retained history, cross-turn verification debt, and resumable chat initialization.

- [ ] **Step 1: Write failing per-turn reset and provider-recovery tests**

Append to `tests/test_agent.py`:

```python
def test_chat_max_steps_and_repetition_counters_reset_each_turn(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("1", "echo", {"text": "same"}),)),
            AssistantTurn(None, (ToolCall("2", "echo", {"text": "same"}),)),
        ]
    )
    agent = make_agent(tmp_path, provider, max_steps=1)
    agent.start_chat()

    first = agent.chat_turn("first")
    second = agent.chat_turn("second")

    assert first.reason is TerminationReason.MAX_STEPS
    assert second.reason is TerminationReason.MAX_STEPS
    assert first.steps == second.steps == 1


def test_chat_provider_failure_preserves_history_for_retry(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [ProviderError("offline"), AssistantTurn("recovered", ())]
    )
    agent = make_agent(tmp_path, provider)
    agent.start_chat()

    failed = agent.chat_turn("first")
    recovered = agent.chat_turn("retry")

    assert failed.reason is TerminationReason.PROVIDER_ERROR
    assert recovered.reason is TerminationReason.COMPLETED
    assert [message.role for message in provider.observed_messages[1]] == [
        Role.SYSTEM,
        Role.USER,
        Role.USER,
    ]
```

- [ ] **Step 2: Run reset/recovery tests and observe any state leakage**

Run: `pytest tests/test_agent.py::test_chat_max_steps_and_repetition_counters_reset_each_turn tests/test_agent.py::test_chat_provider_failure_preserves_history_for_retry -q`

Expected: FAIL until chat failures are non-terminal and counters reset at the beginning of each `chat_turn`.

- [ ] **Step 3: Implement the minimal non-terminal chat failure policy**

Ensure every `_execute` failure path delegates to a mode-aware helper with this behavior:

```python
    def _finish_failure(
        self,
        reason: TerminationReason,
        text: str,
        steps: int,
        *,
        event_mode: Literal["run", "chat"],
        turn_number: int | None,
    ) -> RunResult:
        if event_mode == "chat":
            payload: dict[str, object] = {
                "turn": turn_number or 0,
                "reason": reason.value,
                "steps": steps,
                "message": text,
            }
            self._session.append("turn_failed", payload)
            self._emit("turn_failed", payload)
        else:
            payload = {"reason": reason.value, "steps": steps, "message": text}
            self._session.append("failed", payload)
            self._emit("failed", payload)
        return RunResult(reason, text, steps, self._session.session_id)
```

Active-turn `KeyboardInterrupt` must call this helper with `TerminationReason.INTERRUPTED` in chat mode and retain `_conversation` and `_verification`.

- [ ] **Step 4: Add a failing verification-debt survival test**

Append a test using a successful `write_file` double and a successful verification-marked `run_command` double:

```python
def test_chat_verification_debt_survives_step_limit(tmp_path: Path) -> None:
    write = Tool(
        "write_file",
        "write",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(True),
    )
    verify = Tool(
        "run_command",
        "verify",
        {"type": "object", "properties": {}, "additionalProperties": True},
        lambda _arguments, _context: ToolResult(
            True,
            metadata={
                "verification_kind": "test",
                "workspace_mutation_possible": False,
            },
        ),
    )
    provider = ScriptedProvider(
        [
            AssistantTurn(None, (ToolCall("w", "write_file", {}),)),
            AssistantTurn("premature", ()),
            AssistantTurn(None, (ToolCall("v", "run_command", {}),)),
            AssistantTurn("verified", ()),
        ]
    )
    agent = make_agent(
        tmp_path,
        provider,
        max_steps=1,
        registry=ToolRegistry([write, verify]),
    )
    agent.start_chat()

    first = agent.chat_turn("edit")
    second = agent.chat_turn("finish")
    third = agent.chat_turn("verify now")

    assert first.reason is TerminationReason.MAX_STEPS
    assert second.reason is TerminationReason.MAX_STEPS
    assert third.reason is TerminationReason.MAX_STEPS
    assert any(
        message.role is Role.USER and "requires a successful" in (message.content or "")
        for message in provider.observed_messages[2]
    )
```

This test intentionally uses one step per turn: the premature final is rejected and persisted as a verification reminder; the following turn can execute verification, with completion occurring only in a subsequent provider step or turn.

- [ ] **Step 5: Run state-invariant tests and keep one `_ExecutionState` object**

Run: `pytest tests/test_agent.py::test_chat_verification_debt_survives_step_limit tests/test_agent.py::test_chat_max_steps_and_repetition_counters_reset_each_turn tests/test_agent.py::test_chat_provider_failure_preserves_history_for_retry -q`

Expected: all pass after `_verification` is initialized once and passed by reference into every chat turn.

- [ ] **Step 6: Write and run a restored-chat test**

Append to `tests/test_agent.py`:

```python
def test_restored_chat_waits_for_explicit_turn_and_keeps_turn_number(
    tmp_path: Path,
) -> None:
    session = SessionStore(tmp_path).create()
    session.append("started", {"mode": "chat"})
    messages = [
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "first"),
        Message(Role.ASSISTANT, "done"),
    ]
    for message in messages:
        session.append("message", {"message": message_to_dict(message)})
    session.append("turn_started", {"turn": 1, "task": "first"})
    session.append("turn_completed", {"turn": 1, "steps": 1})
    provider = ScriptedProvider([AssistantTurn("continued", ())])
    agent = Agent(
        provider=provider,
        registry=ToolRegistry([echo_tool()]),
        tool_context=ToolContext(tmp_path, "auto", lambda _reason: True, 30),
        session=session,
        max_steps=2,
        context_char_budget=10_000,
    )

    agent.start_chat(messages)
    assert provider.observed_messages == []
    agent.chat_turn("second")

    turn_started = [
        event for event in session.load_events().events
        if event["event"] == "turn_started"
    ]
    assert turn_started[-1]["payload"]["turn"] == 2
```

Import `message_to_dict` from `coding_agent.session` in the test module.

Run: `pytest tests/test_agent.py::test_restored_chat_waits_for_explicit_turn_and_keeps_turn_number -q`

Expected before restored-chat initialization: FAIL. Expected after using `Conversation.from_messages`, `_replay_execution_state`, and `Session.chat_turn_count`: PASS without a provider request during `start_chat`.

- [ ] **Step 7: Run Agent and context regression suites**

Run: `pytest tests/test_agent.py tests/test_context.py -q`

Expected: all tests pass, including existing compaction/tool-protocol coverage.

- [ ] **Step 8: Commit cross-turn invariants**

```powershell
git add src/coding_agent/agent.py tests/test_agent.py
git commit -m "fix: preserve chat invariants across turns"
```

### Task 4: Route the Root Command into One Continuous REPL

**Files:**
- Modify: `src/coding_agent/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `Agent.start_chat`, `Agent.chat_turn`, `Agent.close_chat`, `Session.mode`, existing `_render_result`, and injected `ProviderFactory`/`InputFunction` seams.
- Produces: `_normalize_argv(argv: Sequence[str] | None) -> list[str]`, `_chat(config: Config, provider: Provider, session: Session, console: Console, input_fn: InputFunction, *, messages: list[Message] | None = None) -> int`, and `_render_chat_turn(result: RunResult, console: Console) -> None`.

- [ ] **Step 1: Write failing argument-normalization tests**

Import `_normalize_argv` next to `main` and append:

```python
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
```

- [ ] **Step 2: Run normalization tests and observe the missing helper**

Run: `pytest tests/test_cli.py::test_empty_argv_selects_chat tests/test_cli.py::test_root_runtime_options_select_chat tests/test_cli.py::test_help_and_existing_subcommands_are_not_rewritten -q`

Expected: collection/import FAIL because `_normalize_argv` does not exist.

- [ ] **Step 3: Implement deterministic argv normalization**

Import `sys` and add:

```python
_SUBCOMMANDS = frozenset({"run", "chat", "sessions", "resume"})


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    if not values:
        return ["chat"]
    if values[0] in _SUBCOMMANDS or values[0] in {"-h", "--help"}:
        return values
    if values[0].startswith("-"):
        return ["chat", *values]
    return values
```

Pass `_normalize_argv(argv)` to `parser.parse_args`. Make the run task optional at parse time with `nargs="?"`, then before configuration loading return code 2 with `coding-agent run requires TASK; use coding-agent for interactive mode.` when `arguments.command == "run" and arguments.task is None`.

- [ ] **Step 4: Run normalization, help, missing-task, and old run tests**

Add:

```python
def test_bare_run_suggests_default_interactive_mode(capsys: Any) -> None:
    code = main(["run"], environ={})

    assert code == 2
    assert "coding-agent for interactive mode" in capsys.readouterr().out
```

Run: `pytest tests/test_cli.py::test_empty_argv_selects_chat tests/test_cli.py::test_root_runtime_options_select_chat tests/test_cli.py::test_help_and_existing_subcommands_are_not_rewritten tests/test_cli.py::test_bare_run_suggests_default_interactive_mode tests/test_cli.py::test_completed_run_exits_zero_and_prints_result -q`

Expected: all pass and `run <task>` remains unchanged.

- [ ] **Step 5: Upgrade `FakeProvider` and write the failing one-session REPL test**

Change `FakeProvider.complete` to append `tuple(messages)` to `self.observed_messages` before returning the next scripted turn. Add:

```python
def test_default_chat_uses_cwd_one_session_and_complete_followup_history(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    console, stream = output_console()
    provider = FakeProvider(
        [
            AssistantTurn(None, (ToolCall("1", "list_files", {"path": "."}),)),
            AssistantTurn("first done", ()),
            AssistantTurn("second done", ()),
        ]
    )
    answers = iter(["检查项目", "继续", "/exit"])

    code = main(
        [],
        environ={"CODING_AGENT_API_KEY": "secret"},
        provider_factory=lambda _config: provider,
        console=console,
        input_fn=lambda _prompt: next(answers),
    )

    assert code == 0
    assert f"Workspace: {tmp_path.resolve()}" in stream.getvalue()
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
    events = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events].count("completed") == 1
```

Import `json` and make the test's `list_files` call use the real registry, thereby asserting real tool-result history rather than a mock call count.

- [ ] **Step 6: Run the REPL test and observe separate-session behavior**

Run: `pytest tests/test_cli.py::test_default_chat_uses_cwd_one_session_and_complete_followup_history -q`

Expected: FAIL because current `_chat` creates one Session and Agent per input and cannot preserve the first turn in the second request.

- [ ] **Step 7: Implement one-session chat startup, turn rendering, and close handling**

Change main to call `_chat(config, provider, store.create(), output, input_fn)`. Implement `_chat` with one Agent:

```python
def _chat(
    config: Config,
    provider: Provider,
    session: Session,
    console: Console,
    input_fn: InputFunction,
    *,
    messages: list[Message] | None = None,
) -> int:
    agent = _make_agent(config, provider, session, console, input_fn)
    agent.start_chat(messages)
    console.print("Coding Agent")
    _print_dynamic(console, f"Workspace: {config.workspace}")
    _print_dynamic(console, f"Session: {session.session_id}")
    console.print("Enter /exit to stop.")
    while True:
        try:
            task = input_fn("task> ").strip()
        except EOFError:
            agent.close_chat()
            return 0
        except KeyboardInterrupt:
            agent.close_chat(interrupted=True)
            return 130
        if task == "/exit":
            agent.close_chat()
            return 0
        if not task:
            continue
        _render_chat_turn(agent.chat_turn(task), console)
```

Implement `_render_chat_turn` to print completed final text and to print non-completed reason/text without translating it into a process exit; every non-prompt interrupt returns to `task>`.

- [ ] **Step 8: Add blank, EOF, prompt-interrupt, root workspace, and turn-failure tests**

Add tests whose inputs are literal iterators or input functions:

```python
@pytest.mark.parametrize("inputs", [["", "/exit"], []])
def test_chat_exit_paths_do_not_call_provider(tmp_path: Path, inputs: list[str]) -> None:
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
```

Also add a prompt function that raises `KeyboardInterrupt` immediately and assert exit code 130 plus one terminal `interrupted` event. Run:

`pytest tests/test_cli.py -q`

Expected: all old and new CLI tests pass; blank input, `/exit`, EOF, and prompt interrupt never call Provider.

- [ ] **Step 9: Add and implement mode-aware resume tests**

Add a chat session with `started(mode="chat")`, a complete system/user/assistant history, and `turn_completed`, then invoke `main(["resume", ...])` with `input_fn` returning `/exit` and assert `provider.observed_messages == []`. Retain the existing tests proving legacy/run resume immediately requests the model and protocol-incomplete histories are rejected.

Run: `pytest tests/test_cli.py -q`

Expected before dispatch change: the chat resume test fails because `Agent.resume` makes an unsolicited request. Expected after branching on `session.mode()`: the chat session enters `_chat(..., messages=messages)` and waits for input; old/run sessions retain immediate continuation.

- [ ] **Step 10: Commit the default continuous CLI**

```powershell
git add src/coding_agent/cli.py tests/test_cli.py
git commit -m "feat: open continuous chat from root command"
```

### Task 5: Document the Interactive and One-Shot Workflows

**Files:**
- Modify: `README.md`
- Modify: `README.txt`
- Modify: `docs/demo-script.md`

**Interfaces:**
- Consumes: the verified command contract from Task 4.
- Produces: copyable Chinese/English usage examples and a shorter real-terminal demo path that do not claim a full-screen TUI or streaming.

- [ ] **Step 1: Update the primary usage section**

Document these literal commands and meanings in both README files:

```powershell
# 当前目录进入连续对话（默认）
coding-agent

# 指定另一个工作目录进入连续对话
coding-agent --workspace "C:\path\to\project"

# 保留的一次性、适合脚本调用的模式
coding-agent run "运行 pytest -q，修复失败项并重新验证"

# 显式连续对话别名
coding-agent chat
```

State that follow-ups share one Session ID and full model/tool history, `/exit` or Ctrl+Z then Enter exits on Windows, `--max-steps` applies per prompt, and provider failures do not discard the interactive session.

- [ ] **Step 2: Update the two-minute demo script**

Replace the long one-shot launch in the recommended recording path with `coding-agent`, then instruct the presenter to type the programming task and one short follow-up such as `再运行一次 pytest -q，并说明是否修改了测试文件` in the same session. Preserve the independent manual verification step and the requirement to record a real terminal with the presenter's own voice.

- [ ] **Step 3: Check documentation diffs and command spelling**

Run: `git diff --check; rg -n "coding-agent( run| chat| --workspace|$)|/exit|max-steps|Session" README.md README.txt docs/demo-script.md`

Expected: no whitespace errors; each supported form and continuous-session semantic appears in the rendered source.

- [ ] **Step 4: Commit documentation separately**

```powershell
git add README.md README.txt docs/demo-script.md
git commit -m "docs: explain continuous interactive usage"
```

### Task 6: Run Full Acceptance and Installed-Wheel Smoke Tests

**Files:**
- Verify: `src/`
- Verify: `tests/`
- Verify: `scripts/`
- Verify: `README.md`
- Verify: `README.txt`
- Verify: built wheel in an operating-system temporary directory

**Interfaces:**
- Consumes: all prior task outputs.
- Produces: fresh evidence for tests, formatting, lint, strict typing, repository verification, wheel installation, root help, default chat, explicit run, Unicode workspace/input, and one-session history.

- [ ] **Step 1: Run the complete deterministic test suite**

Run: `pytest -q`

Expected: every collected test passes with zero failures.

- [ ] **Step 2: Run formatting, lint, and strict type checks**

Run: `ruff format --check src tests scripts; ruff check src tests scripts; pyright --pythonpath .\.venv\Scripts\python.exe src`

Expected: each command exits 0 with no diagnostics requiring changes.

- [ ] **Step 3: Run the repository verification script**

Run: `.\scripts\verify.ps1`

Expected: the script exits 0 and reports its test, static-analysis, submission, and media checks as passing.

- [ ] **Step 4: Build and install the wheel in an isolated temporary environment**

Run these PowerShell commands with a task-specific temporary path:

```powershell
$chatSmokeRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("coding-agent-chat-smoke-" + [guid]::NewGuid().ToString("N"))
$chatWheelDir = Join-Path $chatSmokeRoot "dist"
$chatVenv = Join-Path $chatSmokeRoot "venv"
New-Item -ItemType Directory -Path $chatWheelDir -Force | Out-Null
uv build --wheel --out-dir $chatWheelDir
uv venv $chatVenv
uv pip install --python (Join-Path $chatVenv "Scripts\python.exe") (Get-ChildItem -LiteralPath $chatWheelDir -Filter "*.whl" | Select-Object -First 1).FullName
& (Join-Path $chatVenv "Scripts\coding-agent.exe") --help
```

Expected: build/install commands exit 0 and installed `coding-agent --help` lists `run`, `chat`, `sessions`, and `resume` without requiring an API key.

- [ ] **Step 5: Run a deterministic installed-wheel chat smoke**

Use a short PowerShell pipeline that supplies `/exit` while passing a placeholder non-secret key only to the child process:

```powershell
$env:CODING_AGENT_API_KEY = "wheel-smoke-placeholder"
"/exit" | & (Join-Path $chatVenv "Scripts\coding-agent.exe") --workspace $PWD
Remove-Item Env:CODING_AGENT_API_KEY
```

Expected: the installed executable prints one workspace and Session ID, accepts `/exit`, and exits 0 without contacting a provider.

- [ ] **Step 6: Remove only the verified temporary smoke directory**

Resolve `$chatSmokeRoot`, confirm it starts with `[System.IO.Path]::GetTempPath()`, then remove that exact literal directory:

```powershell
$resolvedChatSmokeRoot = [System.IO.Path]::GetFullPath($chatSmokeRoot)
$resolvedTempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
if (-not $resolvedChatSmokeRoot.StartsWith($resolvedTempRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to remove non-temporary path: $resolvedChatSmokeRoot"
}
Remove-Item -LiteralPath $resolvedChatSmokeRoot -Recurse -Force
```

Expected: only the newly created temporary wheel-smoke directory is removed.

- [ ] **Step 7: Audit requirements and repository state**

Run: `git diff --check; git status --short; git log --oneline -8`

Expected: no unintended generated files or uncommitted production/test changes; commits remain separated into baseline, session metadata, Agent lifecycle/invariants, CLI, and docs.
