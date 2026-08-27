# Coding Agent Design

## 1. Purpose

Build a standalone command-line coding agent that can inspect and modify a local workspace, run commands, and iteratively use a large language model to complete programming tasks. The implementation must demonstrate ownership of the agent loop rather than wrapping an existing agent product or framework.

The primary audience is the Nanjing University software engineering recommendation assessment. The project therefore favors a small, explainable architecture, strong tests, visible safety boundaries, and a reliable two-minute demonstration over a broad feature list.

## 2. Constraints

- Use Python 3.11 or newer.
- Do not use an agent framework or agent SDK.
- Do not use server-hosted file or code-execution tools.
- Implement model communication, response parsing, tool dispatch, context management, termination, and error handling locally.
- Read API credentials only from environment variables or ignored local configuration.
- Support Windows and paths containing Chinese characters.
- Preserve an incremental Git history with independently meaningful commits.
- Keep the submission `README.txt` within 1000 Chinese characters.

## 3. Chosen Approach

Use a provider-neutral core with a manually implemented OpenAI-compatible Chat Completions HTTP adapter. The adapter sends and receives JSON using `httpx`; no vendor agent runtime participates in the loop. A small `rich`-based terminal interface presents progress without coupling display concerns to the core.

This approach is preferred over a vendor SDK because the request and response shapes remain visible and testable, and over a TypeScript implementation because Python offers simpler filesystem, subprocess, and test support under the deadline.

## 4. Architecture

The system is split into focused packages under `src/coding_agent`:

- `config.py`: environment and command-line configuration.
- `models.py`: typed message, tool call, tool result, and completion structures.
- `provider.py`: HTTP transport, retries, validation, and response parsing.
- `context.py`: history storage, output clipping, and deterministic compaction.
- `agent.py`: iterative model/tool loop and termination policy.
- `tools/`: tool specifications, safe filesystem operations, search, patching, and subprocess execution.
- `security.py`: workspace path confinement and command risk classification.
- `session.py`: append-only JSONL trace persistence and session loading.
- `cli.py`: user commands, confirmations, rendering, and exit codes.

The dependency direction is inward: the CLI constructs configuration, provider, context, registry, and agent objects; the agent depends only on interfaces and data models; tools never depend on the CLI or provider.

## 5. Agent Loop

1. Create a system message describing the coding role, tool-use contract, workspace, and completion expectations.
2. Add the user's task.
3. Ask the provider for the next assistant message and optional tool calls.
4. If tool calls exist, validate each call, execute it locally, record the structured result, and append one tool-result message per call.
5. Compact history when the configured approximate character budget is exceeded.
6. Repeat until the model returns a final message without tool calls or a termination guard fires.

Termination guards are a configurable maximum step count, user interruption, repeated identical tool calls, consecutive provider failures, and a total command timeout. A guard produces an explicit non-zero result instead of pretending the task completed.

## 6. Tool Set

The initial tool set is intentionally compact:

- `list_files(path, depth)`: list a bounded workspace subtree.
- `read_file(path, start_line, end_line)`: read a UTF-8 text range with numbered lines.
- `search_text(query, path, glob)`: search workspace text using ripgrep when available and a Python fallback otherwise.
- `write_file(path, content)`: create a new file or replace a file after policy approval.
- `replace_in_file(path, old, new, expected_replacements)`: make exact, reviewable edits and reject ambiguous replacements.
- `run_command(command, timeout_seconds)`: run a PowerShell command in the workspace with time and output limits.

Each tool has a JSON schema sent to the model and a local handler returning `{ok, output, error, metadata}`. Tool exceptions are converted into results the model can reason about; they never crash the loop.

## 7. Safety Model

Filesystem tools resolve and normalize paths, verify that the resolved target remains below the configured workspace, and reject symlink or junction escapes. They never accept a workspace change from model-supplied arguments.

Commands are classified as `safe`, `confirm`, or `blocked`. Destructive filesystem operations, history rewriting, privilege changes, encoded command execution, and commands that target locations outside the workspace are blocked or require explicit approval. The default interactive mode asks before `confirm` commands. `--approval-mode auto` is available for controlled demonstrations, but blocked commands remain blocked.

This is application-level risk reduction, not an operating-system sandbox. Documentation states that distinction explicitly.

## 8. Context Management

The context manager limits every tool output before it enters history. When the approximate character budget is exceeded, it preserves the system prompt, original user task, and most recent interaction groups while replacing older complete assistant-tool groups with a deterministic summary containing tool names, success state, affected paths, and clipped result excerpts.

Tool calls and their corresponding tool results are treated as an atomic group. Compaction never leaves orphaned tool messages. Character counting is deliberately used instead of a model-specific tokenizer so the provider-neutral core remains predictable; the limitation is documented and the budget is configurable.

## 9. Provider and Error Handling

The provider posts to `<base_url>/chat/completions`, where `base_url`, model, API-key environment-variable name, timeout, and retry count are configurable. It supports assistant text plus multiple tool calls in one response.

Network timeouts, connection failures, HTTP 429, and HTTP 5xx responses use bounded exponential backoff. Authentication and other permanent 4xx failures fail immediately. Invalid JSON, missing choices, malformed tool calls, and invalid argument JSON become typed provider errors with safe diagnostic text that never includes credentials.

## 10. Sessions and Observability

Every run receives a session identifier. Events are appended as JSON Lines beneath `.coding-agent/sessions/`, which is ignored by Git. Events include configuration without secrets, model messages, tool requests, tool results, compaction, retries, and termination.

The CLI displays concise live events and can resume a previous non-terminal session by reconstructing its message history. Logs make the two-minute demonstration reproducible and provide evidence for debugging and interview explanations.

## 11. CLI

Primary commands:

- `coding-agent run "<task>"`
- `coding-agent chat`
- `coding-agent sessions`
- `coding-agent resume <session-id>`

Common options select workspace, model, base URL, maximum steps, context budget, and approval mode. Environment variables provide credentials and sensible defaults. Exit code 0 means the model reached a normal final response; configuration, provider, safety, interruption, and step-limit failures use documented non-zero codes.

## 12. Testing

Tests use `pytest` and avoid network access by default:

- Unit tests cover response parsing, retry decisions, path confinement, command classification, each tool, context compaction, and session persistence.
- A scripted fake provider drives loop-level tests for successful completion, tool error recovery, repeated-call termination, and maximum-step termination.
- CLI tests verify help, configuration errors, exit codes, and Unicode workspace paths.
- An optional live smoke test runs only when an API key is present.

Formatting, linting, and type checking use Ruff and Pyright. A final clean-environment installation and test run proves packaging correctness.

## 13. Documentation and Submission

`README.md` explains architecture, safety, configuration, commands, testing, and limitations. `README.txt` is a separate Chinese submission note capped at 1000 Chinese characters and includes the final public repository URL. `docs/demo-script.md` provides a stable task, shot list, timing, narration, and fallback plan for the required MP4 recording.

The actual public repository creation and screen recording depend on the user's authenticated hosting account, API credential, and voice or presentation choice. The local repository will nevertheless include everything needed to execute and record the demonstration in one command.

## 14. Success Criteria

- A clean Python 3.11 environment can install the package and run `coding-agent --help`.
- Offline tests demonstrate a complete read-edit-test-finish agent cycle.
- A configured compatible model can complete a real small programming task inside a temporary workspace.
- The agent rejects filesystem traversal and blocked commands in tests.
- No credential or local session log is tracked by Git.
- Documentation maps every assessment requirement to an implemented feature or submission artifact.
- Git history shows incremental design, implementation, testing, and documentation work.
