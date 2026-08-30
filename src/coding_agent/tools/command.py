from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from coding_agent.models import ToolResult
from coding_agent.tools.base import Tool, ToolContext

_MAX_OUTPUT_CHARS = 40_000
_SENSITIVE_ENVIRONMENT_NAME = re.compile(
    r"API_?KEY|TOKEN|SECRET|PASSWORD|AUTH|CREDENTIAL", re.IGNORECASE
)
_SENSITIVE_DOTENV_PATH = re.compile(
    r"(?<![A-Za-z0-9_.-])\.env"
    r"(?!\.example(?=$|[\s/\\'\"`,;:)\]}]))",
    re.IGNORECASE,
)
_CONTENT_READER_COMMAND = re.compile(
    r"(?:^|[\s\"'])"
    r"(?:get-content|gc|cat|type|more|select-string|sls|rg|grep|findstr|"
    r"format-hex|fhx)(?:\.exe)?(?=\s|[\"']|$)",
    re.IGNORECASE,
)


class CommandRisk(StrEnum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


class VerificationKind(StrEnum):
    TEST = "test"
    LINT = "lint"
    TYPE_CHECK = "type_check"
    BUILD = "build"


_BLOCKED_PATTERNS = (
    r"\b(?:invoke-expression|iex)\b",
    r"-(?:encodedcommand|enc)\b",
    r"\b(?:format-volume|clear-disk|shutdown|stop-computer)\b",
    r"\bstart-process\b[^\r\n]*\b-verb\s+runas\b",
    r"\bgit\s+(?:reset\s+--hard|clean\s+-[a-z]*f|filter-repo)\b",
    r"\bgit\s+push\b[^\r\n]*(?:--force|-f)\b",
    r"\b(?:remove-item|rm|rmdir|ri|del|erase|rd)\b[^\r\n]*(?:-recurse|-r)\b",
    r"\b(?:rm|rmdir|ri|rd)\s+-[a-z]*r[a-z]*f\b",
)

_CONFIRM_PATTERNS = (
    r"\b(?:remove-item|del|erase|rmdir|move-item|rename-item)\b",
    r"\bgit\s+(?:commit|push|rebase|merge|checkout|switch|branch\s+-[dD])\b",
    r"\b(?:pip|uv|npm|pnpm|yarn)\s+(?:install|add|remove|uninstall)\b",
    r"\b(?:invoke-webrequest|curl|wget)\b",
    r"\b(?:python|py|powershell|pwsh|cmd)\s+(?:-c|/c|-command)\b",
)

_SAFE_PATTERNS = (
    r"^(?:get-childitem|gci|ls|dir)(?:\s|$)",
    r"^test-path(?:\s|$)",
    r"^git\s+(?:status|diff|log|show|rev-parse|grep)(?:\s|$)",
    r"^git\s+branch(?:\s+--(?:show-current|list|contains|merged|no-merged))?(?:\s|$)",
    r"^(?:python|py)(?:\.exe)?\s+-m\s+(?:pytest|ruff|pyright)(?:\s|$)",
    r"^(?:pytest|ruff|pyright)(?:\.exe)?(?:\s|$)",
    r"^uv\s+run\b[^\r\n]*\b(?:pytest|ruff|pyright)\b",
)

_NON_EXECUTING_VERIFICATION_OPTION = re.compile(
    r"(?:^|\s)(?:--help|-h|/\?|--version|--collect-only|--co|"
    r"--list-tests|--listtests|--list|--dry-run|--exit-zero|--if-present|"
    r"-list(?:=\S*)?|--no-run|--show-files|--show-settings|--skip-tests|"
    r"-dskiptests(?:=true)?|"
    r"-dmaven\.test\.skip(?:=true)?)(?:\s|$)|"
    r"(?:^|\s)(?:-x|--exclude-task)\s+test(?:\s|$)",
    re.IGNORECASE,
)
_UV_RUN_FLAG_OPTIONS = {
    "--active",
    "--all-extras",
    "--all-groups",
    "--all-packages",
    "--compile-bytecode",
    "--exact",
    "--frozen",
    "--isolated",
    "--locked",
    "--managed-python",
    "--module",
    "--native-tls",
    "--no-binary",
    "--no-build",
    "--no-build-isolation",
    "--no-cache",
    "--no-config",
    "--no-default-groups",
    "--no-dev",
    "--no-editable",
    "--no-env-file",
    "--no-index",
    "--no-managed-python",
    "--no-project",
    "--no-progress",
    "--no-python-downloads",
    "--no-sources",
    "--no-sync",
    "--offline",
    "--only-dev",
    "--quiet",
    "--refresh",
    "--reinstall",
    "--upgrade",
    "--verbose",
    "-m",
    "-n",
    "-q",
    "-u",
    "-v",
}
_UV_RUN_VALUE_OPTIONS = {
    "--allow-insecure-host",
    "--cache-dir",
    "--color",
    "--config-file",
    "--config-setting",
    "--config-settings-package",
    "--default-index",
    "--directory",
    "--env-file",
    "--exclude-newer-package",
    "--exclude-newer",
    "--extra",
    "--extra-index-url",
    "--find-links",
    "--fork-strategy",
    "--group",
    "--index",
    "--index-url",
    "--index-strategy",
    "--keyring-provider",
    "--link-mode",
    "--no-binary-package",
    "--no-build-isolation-package",
    "--no-build-package",
    "--no-extra",
    "--no-group",
    "--only-group",
    "--package",
    "--prerelease",
    "--project",
    "--python",
    "--python-platform",
    "--refresh-package",
    "--reinstall-package",
    "--resolution",
    "--upgrade-package",
    "--with",
    "--with-editable",
    "--with-requirements",
    "-c",
    "-f",
    "-i",
    "-p",
    "-w",
}
_UV_RUN_PREFIX = re.compile(
    r"^uv\s+run(?:\s|$)",
    re.IGNORECASE,
)
_VERIFICATION_PATTERNS: tuple[tuple[VerificationKind, str], ...] = (
    (
        VerificationKind.TEST,
        r"^(?:(?:python|py)(?:\.exe)?\s+-m\s+)?pytest(?:\.exe)?(?:\s|$)",
    ),
    (
        VerificationKind.TEST,
        r"^(?:python|py)(?:\.exe)?\s+-m\s+unittest(?:\s|$)",
    ),
    (VerificationKind.TEST, r"^(?:npm|pnpm)\s+test(?:\s|$)"),
    (VerificationKind.TEST, r"^yarn\s+test(?:\s|$)"),
    (VerificationKind.TEST, r"^cargo\s+test(?:\s|$)"),
    (VerificationKind.TEST, r"^go\s+test(?:\s|$)"),
    (VerificationKind.TEST, r"^dotnet\s+test(?:\s|$)"),
    (VerificationKind.TEST, r"^(?:mvn|gradle)\s+test(?:\s|$)"),
    (
        VerificationKind.LINT,
        r"^(?:(?:python|py)(?:\.exe)?\s+-m\s+)?ruff(?:\.exe)?\s+check(?:\s|$)",
    ),
    (
        VerificationKind.LINT,
        r"^(?:(?:python|py)(?:\.exe)?\s+-m\s+)?ruff(?:\.exe)?\s+format\s+"
        r"(?=[^\r\n]*--check(?:\s|$))",
    ),
    (
        VerificationKind.TYPE_CHECK,
        r"^(?:(?:python|py)(?:\.exe)?\s+-m\s+)?(?:pyright|mypy)(?:\.exe)?"
        r"(?:\s|$)",
    ),
    (VerificationKind.BUILD, r"^(?:python|py)(?:\.exe)?\s+-m\s+build(?:\s|$)"),
    (VerificationKind.BUILD, r"^uv\s+build(?:\s|$)"),
    (VerificationKind.BUILD, r"^(?:npm|pnpm)\s+run\s+build(?:\s|$)"),
    (VerificationKind.BUILD, r"^yarn\s+build(?:\s|$)"),
    (VerificationKind.BUILD, r"^(?:cargo|dotnet|gradle)\s+build(?:\s|$)"),
    (VerificationKind.BUILD, r"^mvn(?:\s+[^\s]+)*\s+package(?:\s|$)"),
)


def classify_command(command: str, workspace: Path) -> CommandRisk:
    normalized = command.strip().lower()
    if not normalized:
        return CommandRisk.BLOCKED
    if _contains_dynamic_or_composed_syntax(command):
        return CommandRisk.BLOCKED
    if _CONTENT_READER_COMMAND.search(command):
        return CommandRisk.BLOCKED
    if _SENSITIVE_DOTENV_PATH.search(command):
        return CommandRisk.BLOCKED
    if any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in _BLOCKED_PATTERNS
    ):
        return CommandRisk.BLOCKED
    if _contains_outside_path(command, workspace):
        return CommandRisk.BLOCKED
    if any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in _CONFIRM_PATTERNS
    ):
        return CommandRisk.CONFIRM
    if any(re.search(pattern, normalized) for pattern in _SAFE_PATTERNS):
        return CommandRisk.SAFE
    return CommandRisk.CONFIRM


def verification_kind_for_command(command: str) -> VerificationKind | None:
    stripped = command.strip()
    if not stripped or _contains_dynamic_or_composed_syntax(command):
        return None
    unwrapped = _unwrap_uv_run(stripped)
    if _UV_RUN_PREFIX.match(stripped) and unwrapped is None:
        return None
    normalized = (unwrapped or stripped).casefold()
    if _NON_EXECUTING_VERIFICATION_OPTION.search(normalized):
        return None
    for kind, pattern in _VERIFICATION_PATTERNS:
        if re.search(pattern, normalized):
            return kind
    return None


def _has_verification_evidence(
    command: str, kind: VerificationKind, output: str
) -> bool:
    normalized = (_unwrap_uv_run(command) or command).casefold()
    if kind is not VerificationKind.TEST:
        return True
    if "unittest" in normalized:
        match = re.search(r"\bRan\s+(\d+)\s+tests?\b", output, re.IGNORECASE)
        return bool(
            match and int(match.group(1)) > 0 and re.search(r"^OK$", output, re.M)
        )
    if "pytest" in normalized:
        matches = re.findall(r"\b(\d+)\s+passed\b", output, re.IGNORECASE)
        return bool(matches and max(int(value) for value in matches) > 0)
    if re.match(r"^go\s+test(?:\s|$)", normalized):
        if re.search(r"no tests to run|\[no test files\]", output, re.I):
            return False
        verbose_evidence = bool(
            re.search(r"^=== RUN\s+\S+", output, re.MULTILINE)
            and re.search(r"^--- PASS:\s+\S+", output, re.MULTILINE)
        )
        package_evidence = bool(re.search(r"^ok\s+\S+\s+\S+", output, re.MULTILINE))
        return verbose_evidence or package_evidence
    if re.match(r"^(?:npm|pnpm)\s+test(?:\s|$)", normalized) or re.match(
        r"^yarn\s+test(?:\s|$)", normalized
    ):
        matches = re.findall(r"\b(\d+)\s+(?:passed|passing)\b", output, re.I)
        return bool(matches and max(int(value) for value in matches) > 0)
    if re.match(r"^cargo\s+test(?:\s|$)", normalized):
        matches = re.findall(r"test result:\s+ok\.\s+(\d+)\s+passed", output, re.I)
        return bool(matches and max(int(value) for value in matches) > 0)
    if re.match(r"^dotnet\s+test(?:\s|$)", normalized):
        matches = re.findall(r"\bPassed:\s*(\d+)\b", output, re.I)
        return bool(matches and max(int(value) for value in matches) > 0)
    if re.match(r"^mvn\s+test(?:\s|$)", normalized):
        matches = re.findall(r"\bTests run:\s*(\d+)\b", output, re.I)
        return bool(matches and max(int(value) for value in matches) > 0)
    if re.match(r"^gradle\s+test(?:\s|$)", normalized):
        matches = re.findall(r"\b(\d+)\s+tests? completed\b", output, re.I)
        return bool(matches and max(int(value) for value in matches) > 0)
    return False


def _unwrap_uv_run(command: str) -> str | None:
    try:
        tokens = shlex.split(command, posix=False)
    except ValueError:
        return None
    if len(tokens) < 3 or [token.casefold() for token in tokens[:2]] != ["uv", "run"]:
        return None

    index = 2
    while index < len(tokens):
        token = tokens[index]
        normalized = token.casefold()
        if normalized == "--":
            index += 1
            break
        if not normalized.startswith("-"):
            break
        name, separator, _value = normalized.partition("=")
        if (
            name in _UV_RUN_FLAG_OPTIONS or re.fullmatch(r"-[qv]+", name)
        ) and not separator:
            index += 1
            continue
        if name in _UV_RUN_VALUE_OPTIONS:
            if separator:
                index += 1
                continue
            if index + 1 >= len(tokens):
                return None
            index += 2
            continue
        return None
    if index >= len(tokens):
        return None
    return " ".join(tokens[index:])


def _contains_dynamic_or_composed_syntax(command: str) -> bool:
    if "$" in command or "`" in command:
        return True
    if re.search(r"%[A-Za-z_][A-Za-z0-9_]*%", command):
        return True

    quote: str | None = None
    for character in command:
        if character in {"'", '"'}:
            if quote is None:
                quote = character
            elif quote == character:
                quote = None
            continue
        if quote is None and character in "&|;><\r\n":
            return True
    return quote is not None


def _contains_outside_path(command: str, workspace: Path) -> bool:
    if "..\\" in command or "../" in command or "\\\\" in command:
        return True
    for match in re.finditer(r"[A-Za-z]:[\\/][^;&|\"'\r\n]*", command):
        raw = match.group(0).strip()
        try:
            candidate = Path(raw).resolve(strict=False)
            common = os.path.commonpath((str(workspace.resolve()), str(candidate)))
        except (OSError, ValueError):
            return True
        if os.path.normcase(common) != os.path.normcase(str(workspace.resolve())):
            return True
    return False


def make_command_tool() -> Tool:
    return Tool(
        "run_command",
        "Run a bounded PowerShell command in the workspace.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        _run_command,
    )


def _run_command(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    command = cast(str, arguments["command"])
    requested_timeout = cast(
        int, arguments.get("timeout_seconds", context.command_timeout)
    )
    timeout = min(requested_timeout, context.command_timeout)
    risk = classify_command(command, context.workspace)
    verification_candidate = verification_kind_for_command(command)
    if risk is CommandRisk.BLOCKED:
        return ToolResult(
            False, error="blocked command: command violates safety policy"
        )
    if (
        risk is CommandRisk.CONFIRM
        and context.approval_mode == "ask"
        and not context.approve(f"Run command requiring confirmation?\n{command}")
    ):
        return ToolResult(False, error="approval denied for command")

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            cwd=context.workspace,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=_safe_subprocess_environment(),
        )
    except subprocess.TimeoutExpired as exc:
        output = _combine_output(_to_text(exc.stdout), _to_text(exc.stderr))
        return ToolResult(
            False,
            output=_clip_output(output),
            error=f"command timed out after {timeout} seconds",
            metadata={
                "timed_out": True,
                "duration_seconds": round(time.perf_counter() - started, 3),
                "risk": risk.value,
                "verification_candidate": (
                    verification_candidate.value if verification_candidate else None
                ),
                "verification_kind": None,
                "workspace_mutation_possible": risk is CommandRisk.CONFIRM,
            },
        )
    output = _combine_output(completed.stdout, completed.stderr)
    succeeded = completed.returncode == 0
    verification_kind = (
        verification_candidate
        if succeeded
        and verification_candidate is not None
        and _has_verification_evidence(command, verification_candidate, output)
        else None
    )
    return ToolResult(
        succeeded,
        output=_clip_output(output),
        error=None
        if completed.returncode == 0
        else f"command exited with code {completed.returncode}",
        metadata={
            "exit_code": completed.returncode,
            "timed_out": False,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "risk": risk.value,
            "verification_candidate": (
                verification_candidate.value if verification_candidate else None
            ),
            "verification_kind": verification_kind.value if verification_kind else None,
            "workspace_mutation_possible": (
                risk is CommandRisk.CONFIRM and verification_kind is None
            ),
        },
    )


def _to_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _combine_output(stdout: str, stderr: str) -> str:
    parts = [part.rstrip() for part in (stdout, stderr) if part.rstrip()]
    return "\n".join(parts)


def _clip_output(output: str) -> str:
    if len(output) <= _MAX_OUTPUT_CHARS:
        return output
    half = (_MAX_OUTPUT_CHARS - 80) // 2
    removed = len(output) - (half * 2)
    return f"{output[:half]}\n...[clipped {removed} characters]...\n{output[-half:]}"


def _safe_subprocess_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if _SENSITIVE_ENVIRONMENT_NAME.search(name) is None
    }
