# Continuous Chat and Default Interactive CLI Design

## 1. Purpose

Make `coding-agent` start an interactive, current-directory coding session by
default, while preserving the existing one-shot `run` command. Interactive
follow-up prompts must share one conversation, one workspace, one session ID,
and the complete assistant/tool history so instructions such as “continue” or
“re-run the tests” refer to earlier work.

This change must retain the existing safety policy, verification-debt rules,
context invariants, session redaction, exit codes for one-shot runs, and all
previous command forms.

## 2. User Requirements

- `coding-agent` enters interactive chat without requiring a positional task.
- The default workspace is the process current directory.
- `coding-agent --workspace <path>` enters interactive chat in another
  workspace.
- Follow-up prompts continue the same model conversation instead of creating a
  new independent run.
- `coding-agent run "<task>"` remains available for scripts and one-shot use.
- `coding-agent chat` remains an explicit alias for the default interactive
  behavior.
- The implementation must be regression-tested before it is accepted.

## 3. Reference Review

The local `ClaudeCode` source tree was reviewed as an interaction reference.
Its root command describes itself as interactive by default, accepts an
optional prompt, uses the current working directory, and separates interactive
operation from explicit non-interactive print mode. It also treats messages and
the session identifier as session-level state rather than starting a new
conversation for every prompt.

The referenced tree is explicitly documented as reconstructed from source maps
and not pristine upstream source. No implementation will be copied from it.
Only these user-facing principles are adopted:

1. launching the root executable with no task starts an interactive session;
2. subsequent prompts belong to one session-level conversation;
3. non-interactive execution remains an explicit, separate mode.

Coding-Agent will keep its much smaller `argparse`, `Conversation`, `Agent`, and
JSONL architecture rather than adopting ClaudeCode's Commander/React TUI.

## 4. Considered Approaches

### 4.1 Reuse the existing chat loop unchanged

The root command could simply be rewritten to `chat`. This is small but does
not meet the requirement: the current `_chat` creates a new `Session` and calls
`Agent.run` for every input, so prompts do not share model history.

### 4.2 Keep one conversation inside the existing Agent (chosen)

Add an explicit interactive lifecycle to `Agent`. One Agent instance owns one
session and, in chat mode, retains one `Conversation` and execution state across
submitted prompts. Both one-shot and interactive modes call the same internal
tool loop.

This preserves one source of truth for tool execution, verification debt,
compaction, repetition handling, and provider errors. It adds state only where
the existing abstraction already owns the provider, registry, workspace, and
session.

### 4.3 Reconstruct and resume the JSONL session for every prompt

Each input could reload messages from disk and invoke the existing resume path.
This introduces unnecessary I/O, repeatedly rebuilds and compacts history, and
confuses a completed turn with a completed session. It is rejected.

## 5. CLI Contract

The supported forms after the change are:

```text
coding-agent
coding-agent --workspace <path>
coding-agent chat [runtime options]
coding-agent run <task> [runtime options]
coding-agent sessions [--workspace <path>]
coding-agent resume <session-id> [runtime options]
```

Behavior:

- no arguments: normalize to `chat`;
- runtime options without a subcommand: normalize to `chat` followed by those
  options;
- `-h` or `--help`: preserve root help instead of rewriting to chat help;
- known subcommands: preserve existing parsing;
- `run` without a task: remain an error, but append a concise hint to run
  `coding-agent` for interactive mode;
- the workspace default remains `Path.cwd()` and is resolved once at startup.

Argument normalization is preferred over duplicating every runtime option on
both the root parser and chat subparser. A small `_normalize_argv` function will
be directly unit-tested for empty input, help, runtime options, and existing
subcommands.

## 6. Interactive User Experience

Startup prints one stable workspace and session identity:

```text
Coding Agent
Workspace: C:\path\to\project
Session: <32 hexadecimal characters>
Enter /exit to stop.

task>
```

Rules:

- blank input is ignored;
- `/exit` closes the chat normally without calling the provider;
- EOF closes the chat normally;
- every other line is appended as a new user message in the same conversation;
- the model's final text ends only the current turn and returns to `task>`;
- `--max-steps` is a per-user-turn limit;
- `--approval-mode`, timeout, model, base URL, and workspace remain fixed for
  the life of the process;
- the same provider instance and HTTP connection pool are reused until exit.

No full-screen TUI, multiline editor, prompt history, `/clear`, `/new`, or
background execution is added in this change. Those are separate features and
would expand the regression surface.

## 7. Agent Lifecycle

### 7.1 One-shot mode

`Agent.run(task)` keeps its public behavior:

1. create `Conversation(SYSTEM_PROMPT, task, budget)`;
2. append a `started` event with `mode: "run"`;
3. execute the shared turn loop;
4. append one terminal `completed`, `failed`, or `interrupted` event;
5. return the existing `RunResult` and CLI exit code.

### 7.2 Chat mode

An Agent instance gains an explicit chat lifecycle:

1. start the session with `mode: "chat"` and no model request;
2. on the first non-empty prompt, create the Conversation and persist the
   system and user messages;
3. on later prompts, append and persist one user message to the retained
   Conversation;
4. reset the identical-call fingerprint and repetition count at the start of
   each user turn so an intentional follow-up cannot inherit repetition state;
5. execute the same internal turn loop with chat event semantics;
6. keep the Conversation and `_ExecutionState` after the turn result;
7. close the entire session only on `/exit`, EOF, or prompt-level interrupt.

The implementation will not duplicate `_execute_tool_calls`, tool-result
serialization, compaction, verification debt, or provider parsing. The existing
`_execute` method will be factored into a shared per-turn operation whose event
policy is selected by the caller.

An Agent instance cannot mix `run` and chat lifecycles. Guard checks will reject
calling one-shot run after chat has started, starting chat twice, submitting a
chat turn before chat initialization, or restoring chat into a non-empty Agent.
This prevents implicit state reuse in tests or future integrations.

## 8. Verification State Across Turns

The same `_ExecutionState` is retained for the whole interactive conversation.
This matters when a turn stops at a step limit or repeated-call guard after a
write: the next user can say “continue”, but the agent still cannot return a
normal final answer until successful verification clears the existing debt.

A successfully completed turn normally has no outstanding failures or
verification debt. Keeping the state nevertheless makes abnormal turn recovery
explicit and avoids replay discrepancies.

`_replay_execution_state` remains the source of truth when restoring history.
Restored chat state is reconstructed from stored assistant/tool messages before
accepting a new user prompt.

## 9. Event and Session Semantics

The first `started` payload gains a backward-compatible `mode` field:

```json
{"mode":"run"}
```

or:

```json
{"mode":"chat"}
```

Old sessions without `mode` are interpreted as `run`.

One-shot terminal events remain unchanged. Chat uses non-terminal events per
prompt:

- `turn_started`: turn number and task;
- `turn_completed`: turn number, steps, and final text;
- `turn_failed`: turn number, reason, steps, and safe error text.

The whole chat receives exactly one terminal event:

- `completed` for `/exit` or EOF;
- `interrupted` for Ctrl+C at the input prompt;
- no terminal event if the process crashes.

Provider errors, maximum steps, repeated calls, and Ctrl+C during active model
or tool execution fail only the current turn. The CLI renders the failure and
returns to `task>` with the conversation and verification state intact.
Consecutive user messages after a provider failure are valid Chat Completions
history; the user may submit “retry” or a revised instruction.

## 10. Resume Semantics

`Session` exposes the recorded mode from its first `started` event. The behavior
of `coding-agent resume` becomes mode-aware:

- old or `run` sessions: preserve the existing immediate continuation behavior;
- `chat` sessions: load and validate messages, reconstruct Conversation and
  execution state, then enter `task>` without making an unsolicited model
  request;
- a zero-turn chat has no message history and is not resumable;
- protocol-incomplete histories remain rejected rather than guessed or repaired;
- terminal chat sessions remain non-resumable.

The original session ID and JSONL file are reused on resume. No fork behavior is
added.

## 11. Error Handling

- Configuration and missing-workspace errors still fail before chat starts.
- Provider and malformed-response errors become `turn_failed` in chat but remain
  terminal `failed` events in one-shot run.
- Tool failures remain structured tool results and are fed back to the model.
- A chat turn that reaches its maximum step count returns to the prompt with
  non-zero-style failure rendering but does not terminate the process.
- Ctrl+C during a turn is caught by Agent, recorded as `turn_failed`, and returns
  to the prompt.
- Ctrl+C while waiting at `task>` records terminal `interrupted` and returns exit
  code 130.
- `/exit` and EOF record terminal `completed` and return exit code 0.

No retry policy, fallback model, or provider transport behavior changes are part
of this feature.

## 12. Files and Dependency Boundaries

Expected implementation files:

- `src/coding_agent/cli.py`: argv normalization, default chat routing, one
  session per REPL, mode-aware resume, and rendering;
- `src/coding_agent/agent.py`: retained chat Conversation/state and shared
  per-turn execution;
- `src/coding_agent/session.py`: backward-compatible mode lookup for run/chat
  resume dispatch;
- `tests/test_cli.py`: root-command, prompt loop, history, exit, and compatibility
  tests;
- `tests/test_agent.py`: multi-turn state, verification debt, error, and step
  reset tests;
- `tests/test_session.py`: mode compatibility and resumability tests;
- `README.md` and `README.txt`: usage and session semantics;
- `docs/demo-script.md`: document the shorter interactive entry without
  changing the evidence task.

Provider, tool, context, and security modules receive no intentional behavior
changes. Existing APIs may be called differently, but the feature must not
weaken their validation.

## 13. Test-Driven Implementation

Tests are written and observed failing before implementation. Required behavior
coverage:

1. empty argv selects chat;
2. root runtime options select chat and use the specified workspace;
3. root help remains root help;
4. explicit `chat` remains supported;
5. `run <task>` remains one-shot and backward-compatible;
6. bare `run` reports the interactive-mode hint;
7. two prompts use one Session ID;
8. the second provider request contains first-turn user, assistant, tool call,
   tool result, final assistant, and second user history;
9. blank input and `/exit` do not call the provider;
10. EOF completes a chat;
11. Ctrl+C at the prompt interrupts a chat;
12. provider failure affects one turn and preserves prior history;
13. maximum steps reset per turn;
14. repeated-call accounting cannot leak incorrectly between unrelated turns;
15. verification debt survives an abnormal turn and blocks premature completion
    in a later turn;
16. compaction still preserves complete assistant/tool groups across turns;
17. old sessions without mode remain run sessions;
18. unfinished chat resume waits for new input before requesting the provider;
19. terminal chat sessions are not resumable;
20. Unicode prompts and workspace paths remain valid.

## 14. Verification and Acceptance

Targeted tests are run after each red/green step. Final acceptance requires:

```powershell
pytest -q
ruff format --check src tests scripts
ruff check src tests scripts
pyright --pythonpath .\.venv\Scripts\python.exe src
.\scripts\verify.ps1
```

The existing installed-wheel smoke must continue to prove:

```text
coding-agent --help
```

Deterministic in-process CLI tests with an injected scripted provider prove the
default chat, follow-up, workspace, exit, and one-shot forms without depending
on OpenRouter availability. A final optional live GLM run may be used as
integration evidence but cannot replace deterministic tests.

## 15. Compatibility and Non-Goals

Compatibility commitments:

- existing one-shot scripts keep working;
- existing run-session JSONL remains readable;
- workspace, approval, model, context, and timeout flags retain their defaults;
- exit-code behavior for `run`, configuration errors, sessions, and old resume
  flows remains unchanged;
- no secrets are added to terminal output or persisted payloads.

Non-goals:

- full-screen Codex/ClaudeCode-style TUI;
- streaming tokens;
- multiline editing or command history;
- `/clear`, `/new`, or custom slash commands beyond `/exit`;
- automatic provider fallback;
- resuming protocol-incomplete assistant/tool groups;
- changing application-level sandbox guarantees.

## 16. Success Criteria

- launching `coding-agent` in a project opens a continuous chat rooted at that
  directory;
- a follow-up prompt demonstrably sees prior user, assistant, and tool messages;
- the whole REPL uses one session ID and one JSONL trace;
- verification debt and context invariants remain enforced across turns;
- transient turn failures do not silently discard the chat;
- old commands, old sessions, tests, typing, packaging, and the two-minute demo
  remain valid;
- documentation describes the distinction between interactive chat and
  one-shot run without claiming unimplemented Codex/ClaudeCode features.
