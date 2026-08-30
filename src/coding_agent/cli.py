from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from rich.console import Console
from rich.table import Table

from coding_agent.agent import Agent
from coding_agent.config import Config, ConfigError, load_config_environment
from coding_agent.context import ContextInvariantError
from coding_agent.models import Message, RunResult, TerminationReason
from coding_agent.provider import OpenAICompatibleProvider, Provider
from coding_agent.session import Session, SessionStore
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.command import make_command_tool
from coding_agent.tools.files import make_file_tools
from coding_agent.tools.search import make_search_tool

ProviderFactory = Callable[[Config], Provider]
InputFunction = Callable[[str], str]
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description="A local coding agent built without an agent framework.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run one coding task")
    run_parser.add_argument("task", nargs="?", help="programming task for the agent")
    _add_runtime_options(run_parser)

    chat_parser = subparsers.add_parser("chat", help="run tasks interactively")
    _add_runtime_options(chat_parser)

    sessions_parser = subparsers.add_parser(
        "sessions", help="list saved local sessions"
    )
    sessions_parser.add_argument("--workspace", default=str(Path.cwd()))

    resume_parser = subparsers.add_parser(
        "resume", help="continue an unfinished session"
    )
    resume_parser.add_argument("session_id")
    _add_runtime_options(resume_parser)
    return parser


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", default=str(Path.cwd()))
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--context-budget", type=int, default=120_000)
    parser.add_argument("--command-timeout", type=int, default=120)
    parser.add_argument("--approval-mode", choices=("ask", "auto"), default="ask")


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    provider_factory: ProviderFactory | None = None,
    console: Console | None = None,
    input_fn: InputFunction = input,
) -> int:
    parser = build_parser()
    try:
        arguments = parser.parse_args(_normalize_argv(argv))
    except SystemExit as exit_signal:
        return int(exit_signal.code or 0)

    output = console or Console()
    if arguments.command == "run" and arguments.task is None:
        output.print(
            "[red]coding-agent run requires TASK; "
            "use coding-agent for interactive mode.[/red]"
        )
        return 2
    workspace = Path(str(arguments.workspace)).expanduser().resolve()
    if not workspace.is_dir():
        _print_dynamic(output, f"Workspace does not exist: {workspace}", style="red")
        return 2
    if arguments.command == "sessions":
        return _list_sessions(workspace, output)

    source = (
        load_config_environment(os.environ, Path.cwd() / ".env")
        if environ is None
        else environ
    )
    try:
        config = Config.from_env(
            workspace=workspace,
            environ=source,
            base_url=arguments.base_url,
            model=arguments.model,
            max_steps=arguments.max_steps,
            context_char_budget=arguments.context_budget,
            command_timeout=arguments.command_timeout,
            approval_mode=arguments.approval_mode,
        )
    except ConfigError as error:
        _print_dynamic(output, f"Configuration error: {error}", style="red")
        return 2

    factory = provider_factory or _make_provider
    provider = factory(config)
    store = SessionStore(config.workspace, secrets=(config.api_key,))
    if arguments.command == "run":
        result = _run_task(
            str(arguments.task), config, provider, store.create(), output, input_fn
        )
        return _render_result(result, output)
    if arguments.command == "chat":
        return _chat(config, provider, store.create(), output, input_fn)
    if arguments.command == "resume":
        try:
            session = store.open(str(arguments.session_id))
        except (ValueError, FileNotFoundError) as error:
            _print_dynamic(output, f"Cannot resume session: {error}", style="red")
            return 2
        if not session.is_resumable():
            output.print("[red]Cannot resume session:[/red] session is not resumable")
            return 2
        try:
            messages = session.load_messages()
            if len(messages) < 2:
                raise ValueError("session has no recoverable conversation")
            if session.mode() == "chat":
                return _chat(
                    config,
                    provider,
                    session,
                    output,
                    input_fn,
                    messages=messages,
                )
            agent = _make_agent(config, provider, session, output, input_fn)
            result = agent.resume(messages)
        except (ContextInvariantError, ValueError) as error:
            _print_dynamic(output, f"Cannot resume session: {error}", style="red")
            return 2
        return _render_result(result, output)
    output.print("[red]Unknown command.[/red]")
    return 2


def _make_provider(config: Config) -> Provider:
    return OpenAICompatibleProvider(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
    )


def _registry() -> ToolRegistry:
    return ToolRegistry([*make_file_tools(), make_search_tool(), make_command_tool()])


def _make_agent(
    config: Config,
    provider: Provider,
    session: Session,
    console: Console,
    input_fn: InputFunction,
) -> Agent:
    def approve(reason: str) -> bool:
        answer = input_fn(f"{reason}\nApprove? [y/N] ")
        return answer.strip().lower() in {"y", "yes"}

    def display_event(event: str, payload: Mapping[str, object]) -> None:
        if event == "tool_call":
            _print_dynamic(console, f"tool {payload.get('name')}", style="cyan")
        elif event == "tool_result":
            state = "ok" if payload.get("ok") is True else "error"
            _print_dynamic(
                console, f"result {payload.get('name')}: {state}", style="dim"
            )
        elif event == "compaction":
            removed = payload.get("removed_characters")
            _print_dynamic(console, f"context compacted: -{removed} chars", style="dim")

    return Agent(
        provider=provider,
        registry=_registry(),
        tool_context=ToolContext(
            config.workspace,
            config.approval_mode,
            approve,
            config.command_timeout,
        ),
        session=session,
        max_steps=config.max_steps,
        context_char_budget=config.context_char_budget,
        event_sink=display_event,
        model_name=config.model,
    )


def _run_task(
    task: str,
    config: Config,
    provider: Provider,
    session: Session,
    console: Console,
    input_fn: InputFunction,
) -> RunResult:
    _print_dynamic(console, f"Session {session.session_id}", style="bold")
    return _make_agent(config, provider, session, console, input_fn).run(task)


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


def _render_chat_turn(result: RunResult, console: Console) -> None:
    if result.reason is TerminationReason.COMPLETED:
        console.print(_safe_for_console(result.final_text, console), markup=False)
        return
    _print_dynamic(console, result.reason.value, style="bold yellow")
    console.print(_safe_for_console(result.final_text, console), markup=False)


def _list_sessions(workspace: Path, console: Console) -> int:
    sessions = SessionStore(workspace).list_sessions()
    if not sessions:
        console.print("No sessions found.")
        return 0
    table = Table("Session", "Updated (UTC)", "Events", "Resumable")
    for info in sessions:
        table.add_row(
            info.session_id,
            info.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            str(info.event_count),
            "yes" if info.resumable else "no",
        )
    console.print(table)
    return 0


def _render_result(result: RunResult, console: Console) -> int:
    if result.reason is TerminationReason.COMPLETED:
        console.print("\n[bold green]Completed[/bold green]")
        console.print(_safe_for_console(result.final_text, console), markup=False)
        return 0
    _print_dynamic(console, f"\n{result.reason.value}", style="bold yellow")
    console.print(_safe_for_console(result.final_text, console), markup=False)
    if result.reason in {
        TerminationReason.MAX_STEPS,
        TerminationReason.REPEATED_CALL,
    }:
        return 3
    if result.reason is TerminationReason.PROVIDER_ERROR:
        return 4
    return 130


def _safe_for_console(text: str, console: Console) -> str:
    encoding = getattr(console.file, "encoding", None)
    if not isinstance(encoding, str):
        return text
    try:
        text.encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return text.encode(encoding, errors="replace").decode(encoding)
    return text


def _print_dynamic(console: Console, text: str, *, style: str | None = None) -> None:
    console.print(_safe_for_console(text, console), markup=False, style=style)


def entrypoint() -> None:
    raise SystemExit(main())
