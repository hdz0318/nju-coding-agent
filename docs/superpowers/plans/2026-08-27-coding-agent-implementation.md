# Coding Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tested, explainable command-line coding agent that uses an OpenAI-compatible model to edit a local workspace and run commands without any agent framework.

**Architecture:** A provider-neutral agent loop coordinates typed messages, deterministic context management, a safe local tool registry, and append-only session traces. A manual HTTP adapter handles the OpenAI-compatible Chat Completions protocol, while a thin Rich CLI owns user interaction and approval prompts.

**Tech Stack:** Python 3.11+, httpx, Rich, pytest, Ruff, Pyright, hatchling

**Spec:** `docs/superpowers/specs/2026-08-27-coding-agent-design.md`

## Global Constraints

- Use Python 3.11 or newer.
- Do not use an agent framework or agent SDK.
- Do not use server-hosted file or code-execution tools.
- Implement model communication, response parsing, tool dispatch, context management, termination, and error handling locally.
- Read API credentials only from environment variables or ignored local configuration.
- Support Windows and paths containing Chinese characters.
- Preserve an incremental Git history with independently meaningful commits.
- Keep the submission `README.txt` within 1000 Chinese characters.

## File Map

- `pyproject.toml`: package metadata, console entry point, dependencies, and tool configuration.
- `.gitignore`: credentials, environments, caches, build artifacts, and local sessions.
- `src/coding_agent/models.py`: immutable protocol and execution data structures.
- `src/coding_agent/config.py`: environment and CLI configuration validation.
- `src/coding_agent/provider.py`: OpenAI-compatible transport and parser.
- `src/coding_agent/security.py`: path confinement and command classification.
- `src/coding_agent/tools/base.py`: schemas, execution context, and registry.
- `src/coding_agent/tools/files.py`: list, read, write, and exact replacement handlers.
- `src/coding_agent/tools/search.py`: ripgrep and Python text-search implementations.
- `src/coding_agent/tools/command.py`: bounded PowerShell subprocess execution.
- `src/coding_agent/context.py`: message grouping, clipping, and compaction.
- `src/coding_agent/session.py`: JSONL event trace and resumption data.
- `src/coding_agent/agent.py`: iterative orchestration and termination.
- `src/coding_agent/cli.py`: argparse commands, Rich rendering, and approvals.
- `tests/`: unit, integration, CLI, and offline end-to-end tests mirroring modules.
- `README.md`: public technical documentation.
- `README.txt`: Chinese submission note.
- `docs/demo-script.md`: two-minute demo and interview script.

---

### Task 1: Package Foundation, Models, and Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/coding_agent/__init__.py`
- Create: `src/coding_agent/__main__.py`
- Create: `src/coding_agent/models.py`
- Create: `src/coding_agent/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: environment variables `CODING_AGENT_API_KEY`, `CODING_AGENT_BASE_URL`, and `CODING_AGENT_MODEL`.
- Produces: `Config.from_env(...) -> Config`, `Message`, `ToolCall`, `ToolResult`, `AssistantTurn`, `RunResult`, and `TerminationReason`.

- [ ] **Step 1: Write configuration tests**

```python
def test_config_requires_api_key(monkeypatch):
    monkeypatch.delenv("CODING_AGENT_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="CODING_AGENT_API_KEY"):
        Config.from_env(workspace=Path.cwd())

def test_config_accepts_unicode_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "中文项目"
    workspace.mkdir()
    monkeypatch.setenv("CODING_AGENT_API_KEY", "secret")
    config = Config.from_env(workspace=workspace)
    assert config.workspace == workspace.resolve()
```

- [ ] **Step 2: Run the tests and verify the expected import failure**

Run: `py -3.11 -m pytest tests/test_config.py -q`

Expected: collection fails because `coding_agent.config` does not exist.

- [ ] **Step 3: Implement package metadata and typed models**

Use dataclasses and enums with these exact public signatures:

```python
class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class AssistantTurn:
    content: str | None
    tool_calls: tuple[ToolCall, ...]

class TerminationReason(StrEnum):
    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    REPEATED_CALL = "repeated_call"
    PROVIDER_ERROR = "provider_error"
    INTERRUPTED = "interrupted"

@dataclass(frozen=True, slots=True)
class RunResult:
    reason: TerminationReason
    final_text: str
    steps: int
    session_id: str
```

- [ ] **Step 4: Implement validated configuration**

`Config` must normalize the workspace, strip a trailing slash from the base URL, reject a missing directory, require a non-empty key, and provide defaults `model="gpt-4.1-mini"`, `max_steps=30`, `context_char_budget=120_000`, `command_timeout=120`, and `approval_mode="ask"`.

- [ ] **Step 5: Run quality checks**

Run: `py -3.11 -m pytest tests/test_config.py -q && py -3.11 -m ruff check src tests && py -3.11 -m pyright src`

Expected: all commands exit 0.

- [ ] **Step 6: Commit**

```powershell
git add pyproject.toml .gitignore src tests/test_config.py
git commit -m "chore: establish package and configuration"
```

### Task 2: OpenAI-Compatible Provider

**Files:**
- Create: `src/coding_agent/provider.py`
- Create: `tests/test_provider.py`

**Interfaces:**
- Consumes: `Message`, tool JSON schemas, and `Config` transport settings.
- Produces: `Provider.complete(messages, tools) -> AssistantTurn`, `ProviderError`, and `messages_to_wire(messages) -> list[dict[str, Any]]`.

- [ ] **Step 1: Write parser and transport tests**

Cover plain text, multiple tool calls, malformed argument JSON, missing choices, HTTP 401 without retry, and HTTP 429 followed by success. Build requests with `httpx.MockTransport` so no network is used.

```python
def test_parses_multiple_tool_calls(provider):
    turn = provider._parse_response({"choices": [{"message": {
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.py\"}"}},
            {"id": "b", "type": "function", "function": {"name": "run_command", "arguments": "{\"command\":\"pytest\"}"}},
        ],
    }}]})
    assert [call.name for call in turn.tool_calls] == ["read_file", "run_command"]
```

- [ ] **Step 2: Run tests and verify failure**

Run: `py -3.11 -m pytest tests/test_provider.py -q`

Expected: import fails because `coding_agent.provider` does not exist.

- [ ] **Step 3: Implement wire serialization and strict parsing**

Assistant messages with tool calls must serialize the original call IDs and JSON arguments. Tool messages must include `tool_call_id` and `name`. Reject missing IDs, names, choices, or non-object argument JSON with `ProviderError`.

- [ ] **Step 4: Implement bounded retry transport**

Expose:

```python
class Provider(Protocol):
    def complete(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> AssistantTurn: ...

class OpenAICompatibleProvider:
    def __init__(self, *, base_url: str, api_key: str, model: str,
                 timeout_seconds: float = 60, max_retries: int = 3,
                 transport: httpx.BaseTransport | None = None) -> None: ...
```

Retry connection errors, timeouts, 429, and 5xx with delays `0.5`, `1.0`, and `2.0` seconds. Never include the bearer token in exception messages.

- [ ] **Step 5: Run focused and full tests**

Run: `py -3.11 -m pytest tests/test_provider.py -q && py -3.11 -m pytest -q`

Expected: all tests pass.

- [ ] **Step 6: Commit**

```powershell
git add src/coding_agent/provider.py tests/test_provider.py
git commit -m "feat: add compatible model provider"
```

### Task 3: Workspace Security and File Tools

**Files:**
- Create: `src/coding_agent/security.py`
- Create: `src/coding_agent/tools/__init__.py`
- Create: `src/coding_agent/tools/base.py`
- Create: `src/coding_agent/tools/files.py`
- Create: `tests/tools/test_files.py`
- Create: `tests/test_security.py`

**Interfaces:**
- Consumes: configured workspace and JSON tool arguments.
- Produces: `resolve_workspace_path(workspace, supplied) -> Path`, `Tool`, `ToolRegistry.execute(call, context) -> ToolResult`, and five file-tool factories.

- [ ] **Step 1: Write path escape and file behavior tests**

```python
@pytest.mark.parametrize("value", ["../outside.txt", "C:/Windows/win.ini"])
def test_rejects_workspace_escape(tmp_path, value):
    with pytest.raises(PathSecurityError):
        resolve_workspace_path(tmp_path, value)

def test_replace_rejects_ambiguous_match(tmp_path, registry, context):
    (tmp_path / "a.txt").write_text("x x", encoding="utf-8")
    result = registry.execute(ToolCall("1", "replace_in_file", {
        "path": "a.txt", "old": "x", "new": "y", "expected_replacements": 1,
    }), context)
    assert not result.ok
    assert "expected 1" in result.error
```

Also cover Chinese filenames, line ranges, directory depth, missing parents, byte-size output limits, and a symlink or junction escape where the platform supports it.

- [ ] **Step 2: Run tests and verify failure**

Run: `py -3.11 -m pytest tests/test_security.py tests/tools/test_files.py -q`

Expected: imports fail for the new modules.

- [ ] **Step 3: Implement path confinement**

Resolve targets with `Path.resolve(strict=False)`, compare them using `os.path.commonpath`, and verify existing ancestors do not resolve outside the workspace. Convert all failures into `PathSecurityError` with the supplied relative path but never unrelated host paths.

- [ ] **Step 4: Implement registry and tool schemas**

```python
@dataclass(frozen=True, slots=True)
class ToolContext:
    workspace: Path
    approval_mode: str
    approve: Callable[[str], bool]
    command_timeout: int

@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], ToolResult]

class ToolRegistry:
    def schemas(self) -> list[dict[str, Any]]: ...
    def execute(self, call: ToolCall, context: ToolContext) -> ToolResult: ...
```

The registry must reject unknown tools and missing required JSON-schema properties without throwing out of `execute`.

- [ ] **Step 5: Implement file tools**

Use UTF-8 with explicit readable decoding errors. `write_file` requires approval when replacing an existing file. `replace_in_file` writes only when the exact occurrence count matches. Return affected relative path and byte count in metadata.

- [ ] **Step 6: Run focused and full checks**

Run: `py -3.11 -m pytest tests/test_security.py tests/tools/test_files.py -q && py -3.11 -m ruff check src tests`

Expected: all commands exit 0.

- [ ] **Step 7: Commit**

```powershell
git add src/coding_agent/security.py src/coding_agent/tools tests/test_security.py tests/tools/test_files.py
git commit -m "feat: add confined workspace file tools"
```

### Task 4: Search and Command Tools

**Files:**
- Create: `src/coding_agent/tools/search.py`
- Create: `src/coding_agent/tools/command.py`
- Create: `tests/tools/test_search.py`
- Create: `tests/tools/test_command.py`

**Interfaces:**
- Consumes: `ToolContext` and validated model arguments.
- Produces: `make_search_tool() -> Tool`, `make_command_tool() -> Tool`, `classify_command(command, workspace) -> CommandRisk`.

- [ ] **Step 1: Write search and command-policy tests**

Test ripgrep-independent search on Chinese content, glob filtering, clipped matches, successful commands, non-zero exits, timeout, clipped stdout/stderr, and these command classes:

```python
@pytest.mark.parametrize("command", ["git status --short", "python -m pytest -q", "Get-ChildItem"])
def test_safe_commands(command, workspace):
    assert classify_command(command, workspace) is CommandRisk.SAFE

@pytest.mark.parametrize("command", ["Remove-Item a.txt", "git reset --hard", "Invoke-Expression $x", "powershell -EncodedCommand AAAA"])
def test_risky_or_blocked_commands(command, workspace):
    assert classify_command(command, workspace) is not CommandRisk.SAFE
```

- [ ] **Step 2: Verify tests fail**

Run: `py -3.11 -m pytest tests/tools/test_search.py tests/tools/test_command.py -q`

Expected: imports fail for the new modules.

- [ ] **Step 3: Implement deterministic search**

Prefer `rg --json` when `shutil.which("rg")` succeeds; otherwise walk files with `Path.rglob`, `fnmatch`, and UTF-8 decoding. Limit searched files to 10,000, matches to 200, and returned text to 40,000 characters.

- [ ] **Step 4: Implement command classification and execution**

Use `subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command], cwd=workspace, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=...)`. Block encoded or dynamic evaluation, recursive deletion, disk formatting, shutdown, privilege changes, and Git history rewriting. Require approval for ordinary deletion, network download, package installation, and Git commits or pushes.

- [ ] **Step 5: Run tests and quality checks**

Run: `py -3.11 -m pytest tests/tools -q && py -3.11 -m ruff check src tests && py -3.11 -m pyright src`

Expected: all commands exit 0.

- [ ] **Step 6: Commit**

```powershell
git add src/coding_agent/tools/search.py src/coding_agent/tools/command.py tests/tools/test_search.py tests/tools/test_command.py
git commit -m "feat: add search and guarded command tools"
```

### Task 5: Context Management

**Files:**
- Create: `src/coding_agent/context.py`
- Create: `tests/test_context.py`

**Interfaces:**
- Consumes: ordered `Message` values.
- Produces: `Conversation.add(message)`, `Conversation.messages`, `Conversation.compact() -> CompactionReport`, and `clip_text(text, limit) -> str`.

- [ ] **Step 1: Write context-invariant tests**

```python
def test_compaction_preserves_tool_groups():
    conversation = populated_conversation(budget=500)
    report = conversation.compact()
    ids = {call.id for message in conversation.messages for call in message.tool_calls}
    assert all(message.tool_call_id in ids for message in conversation.messages if message.role is Role.TOOL)
    assert report.removed_characters > 0

def test_context_keeps_system_task_and_latest_group():
    conversation = populated_conversation(budget=500)
    latest = conversation.messages[-2:]
    conversation.compact()
    assert conversation.messages[0].role is Role.SYSTEM
    assert conversation.messages[1].role is Role.USER
    assert conversation.messages[-2:] == latest
```

Also test clipping head and tail, a single oversized current group, and no-op compaction below budget.

- [ ] **Step 2: Verify tests fail**

Run: `py -3.11 -m pytest tests/test_context.py -q`

Expected: import fails for `coding_agent.context`.

- [ ] **Step 3: Implement clipping and atomic grouping**

Use the marker `\n...[clipped N characters]...\n`, retain both head and tail, and group each assistant message containing tool calls with its immediately following matching tool messages. Raise `ContextInvariantError` when an orphan tool result is added.

- [ ] **Step 4: Implement deterministic compaction**

Preserve the first system and user messages and the newest complete group. Replace each removable old group with one user-visible system summary that lists tool names, success markers parsed from tool JSON, relative paths from metadata, and clipped excerpts. Continue until within budget or only protected content remains.

- [ ] **Step 5: Run tests and commit**

Run: `py -3.11 -m pytest tests/test_context.py -q && py -3.11 -m pytest -q`

```powershell
git add src/coding_agent/context.py tests/test_context.py
git commit -m "feat: manage bounded conversation context"
```

### Task 6: Session Trace Persistence

**Files:**
- Create: `src/coding_agent/session.py`
- Create: `tests/test_session.py`

**Interfaces:**
- Consumes: event names and JSON-serializable payloads.
- Produces: `SessionStore.create() -> Session`, `Session.append(event, payload)`, `Session.load_messages() -> list[Message]`, and `SessionStore.list_sessions() -> list[SessionInfo]`.

- [ ] **Step 1: Write append, redaction, and recovery tests**

Verify JSONL remains valid after multiple events, secrets under keys matching `api_key|authorization|token` are replaced by `"[REDACTED]"`, Unicode round-trips, corrupt final lines are reported but prior events load, and message reconstruction retains tool-call IDs.

- [ ] **Step 2: Verify tests fail**

Run: `py -3.11 -m pytest tests/test_session.py -q`

Expected: import fails for `coding_agent.session`.

- [ ] **Step 3: Implement append-only traces**

Use UUID4 hex session IDs and `.coding-agent/sessions/<id>.jsonl`. Each line contains ISO-8601 UTC timestamp, event name, schema version 1, and redacted payload. Flush and `os.fsync` after terminal events.

- [ ] **Step 4: Implement listing and recovery**

Sort session summaries newest first and label a session resumable only when it has messages but no completed, failed, or interrupted terminal event.

- [ ] **Step 5: Run tests and commit**

Run: `py -3.11 -m pytest tests/test_session.py -q && py -3.11 -m pytest -q`

```powershell
git add src/coding_agent/session.py tests/test_session.py
git commit -m "feat: persist resumable agent sessions"
```

### Task 7: Agent Orchestration Loop

**Files:**
- Create: `src/coding_agent/agent.py`
- Create: `tests/test_agent.py`

**Interfaces:**
- Consumes: `Provider`, `Conversation`, `ToolRegistry`, `ToolContext`, and `Session`.
- Produces: `Agent.run(task) -> RunResult` and `Agent.resume(messages) -> RunResult`.

- [ ] **Step 1: Write scripted-provider loop tests**

Implement a `ScriptedProvider` fixture whose `complete` method pops predefined `AssistantTurn` values. Cover:

- read tool followed by final completion;
- two tool calls in one turn;
- unknown tool error returned to the model;
- three identical calls causing `REPEATED_CALL`;
- max steps causing `MAX_STEPS`;
- provider failure causing `PROVIDER_ERROR`;
- `KeyboardInterrupt` causing `INTERRUPTED`.

```python
def test_agent_executes_tool_then_finishes(agent_factory):
    provider = ScriptedProvider([
        AssistantTurn(None, (ToolCall("1", "read_file", {"path": "a.py"}),)),
        AssistantTurn("Tests pass and the task is complete.", ()),
    ])
    result = agent_factory(provider).run("Inspect a.py")
    assert result.reason is TerminationReason.COMPLETED
    assert result.steps == 2
```

- [ ] **Step 2: Verify tests fail**

Run: `py -3.11 -m pytest tests/test_agent.py -q`

Expected: import fails for `coding_agent.agent`.

- [ ] **Step 3: Implement the system prompt and loop**

The prompt must tell the model to inspect before editing, use exact relative paths, run relevant tests, recover from tool errors, avoid claiming success without evidence, and finish with a concise change/test summary. Append assistant and tool messages in protocol order and persist every event.

- [ ] **Step 4: Implement termination guards**

Fingerprint calls with `sha256(name + canonical JSON arguments)`. Terminate after the same fingerprint appears three consecutive times. Count provider turns as steps. On provider error, interruption, or guard termination, write a terminal session event and return a non-completed result.

- [ ] **Step 5: Run full tests and commit**

Run: `py -3.11 -m pytest tests/test_agent.py -q && py -3.11 -m pytest -q`

```powershell
git add src/coding_agent/agent.py tests/test_agent.py
git commit -m "feat: orchestrate iterative coding tasks"
```

### Task 8: Command-Line Interface and Offline End-to-End Flow

**Files:**
- Create: `src/coding_agent/cli.py`
- Create: `tests/test_cli.py`
- Create: `tests/test_e2e_offline.py`

**Interfaces:**
- Consumes: command-line arguments, environment, and constructed application components.
- Produces: console command `coding-agent`, subcommands `run`, `chat`, `sessions`, and `resume`, plus documented exit codes.

- [ ] **Step 1: Write CLI tests**

Call `main(argv, environ, provider_factory)` directly. Verify help exits 0 without an API key, missing key exits 2, completed run exits 0, guarded termination exits 3, provider failure exits 4, and Unicode workspace arguments work.

- [ ] **Step 2: Write the offline end-to-end test**

In a temporary project, script the provider to read `calculator.py`, replace a faulty addition expression, run `python -m pytest -q`, and finish. Assert the file changed, command output contains `passed`, session trace contains all events, and no operation escaped the workspace.

- [ ] **Step 3: Verify tests fail**

Run: `py -3.11 -m pytest tests/test_cli.py tests/test_e2e_offline.py -q`

Expected: import fails for `coding_agent.cli`.

- [ ] **Step 4: Implement argparse and Rich rendering**

Keep dependency injection in `main` for tests. Do not load the API key for `--help` or `sessions`. In `ask` mode, render the risk reason and require an exact `y` or `yes`; EOF declines. Ensure command output and model final text are readable in non-color terminals.

- [ ] **Step 5: Implement chat and resume**

`chat` accepts tasks until `/exit`; each task receives a new session. `resume` reconstructs a resumable session and continues it without duplicating the original system or user messages.

- [ ] **Step 6: Run package and CLI checks**

Run: `py -3.11 -m pip install -e . && coding-agent --help && py -3.11 -m pytest -q && py -3.11 -m ruff check src tests && py -3.11 -m pyright src`

Expected: installation succeeds, help lists all four subcommands, and all checks exit 0.

- [ ] **Step 7: Commit**

```powershell
git add src/coding_agent/cli.py tests/test_cli.py tests/test_e2e_offline.py src/coding_agent/__main__.py
git commit -m "feat: deliver coding agent command line workflow"
```

### Task 9: Public Documentation and Submission Assets

**Files:**
- Create: `README.md`
- Create: `README.txt`
- Create: `docs/demo-script.md`
- Create: `examples/buggy-calculator/calculator.py`
- Create: `examples/buggy-calculator/test_calculator.py`
- Create: `scripts/check_submission.py`
- Create: `tests/test_submission.py`

**Interfaces:**
- Consumes: installed CLI, `git remote get-url origin`, and documented environment variables.
- Produces: public documentation, a stable demo project, validated submission text, and a two-minute recording script.

- [ ] **Step 1: Write submission-validator tests**

Test that validation rejects README text over 1000 Chinese characters, missing repository URLs, credential-like strings, missing required sections, video files over 200 MiB, and non-MP4 extensions. Test a compliant temporary submission passes.

- [ ] **Step 2: Verify tests fail**

Run: `py -3.11 -m pytest tests/test_submission.py -q`

Expected: validation module is missing.

- [ ] **Step 3: Implement `scripts/check_submission.py`**

Expose `count_han_characters(text)`, `validate_readme(path)`, `validate_video(path)`, and a CLI accepting `--readme` plus optional `--video`. Detect secrets with conservative patterns for bearer tokens and common API-key prefixes without printing the matched value.

- [ ] **Step 4: Write public documentation**

Document installation, the four commands, all environment variables, architecture, context strategy, security boundary, tests, limitations, and a Mermaid loop diagram. Clearly state that command classification is not an OS sandbox.

- [ ] **Step 5: Build the demo and recording script**

The demo task is: fix subtraction in a calculator, add zero and negative-number tests, run the suite, and summarize changes. The script budgets 15 seconds for introduction, 70 seconds for an accelerated agent run, 25 seconds for architecture, and 10 seconds for results and repository link.

- [ ] **Step 6: Generate the final README.txt from the configured remote**

Read the URL with `git remote get-url origin`; use it verbatim. Include four labeled paragraphs: repository, run instructions, features, and note. If no public remote exists, keep `README.txt` out of the commit until a real URL is configured rather than writing a placeholder.

- [ ] **Step 7: Run documentation tests and commit available assets**

Run: `py -3.11 -m pytest tests/test_submission.py -q && py -3.11 scripts/check_submission.py --readme README.txt`

```powershell
git add README.md README.txt docs/demo-script.md examples scripts/check_submission.py tests/test_submission.py
git commit -m "docs: prepare assessment and demo materials"
```

### Task 10: Final Verification and Repository Audit

**Files:**
- Modify only files proven defective by the checks below.

**Interfaces:**
- Consumes: the complete repository.
- Produces: evidence that packaging, behavior, safety, documentation, and history meet the assessment requirements.

- [ ] **Step 1: Test a clean installation**

Create `.venv-verify` with Python 3.11, install the package and dev dependencies, run `coding-agent --help`, then run the full suite. The environment remains ignored by Git.

- [ ] **Step 2: Run all static checks**

Run: `.\.venv-verify\Scripts\python.exe -m ruff format --check src tests scripts && .\.venv-verify\Scripts\python.exe -m ruff check src tests scripts && .\.venv-verify\Scripts\python.exe -m pyright src`

Expected: every command exits 0 with no diagnostics.

- [ ] **Step 3: Run security and secret audits**

Run the traversal, command-policy, and redaction tests explicitly. Search tracked files and Git history for private-key headers, bearer credentials, and common API-key prefixes. Confirm `.coding-agent`, `.env`, and virtual environments are untracked.

- [ ] **Step 4: Run offline demonstration**

Run the fake-provider end-to-end test with `-s` and verify the saved trace contains read, edit, test, and completion events.

- [ ] **Step 5: Run an optional real-model smoke test**

When `CODING_AGENT_API_KEY` is set, copy the demo fixture to a temporary workspace and run one bounded task with `--max-steps 12`. If no key is present, report this check as unavailable rather than treating it as passed.

- [ ] **Step 6: Inspect Git history and working tree**

Run: `git log --oneline --decorate --reverse && git status --short --branch && git diff --check`

Expected: incremental commits are present, the working tree is clean, and no whitespace errors are reported.

- [ ] **Step 7: Commit any verification-only corrections**

```powershell
git add -u
git commit -m "fix: resolve final verification findings"
```

Skip this commit when no corrections were needed.
