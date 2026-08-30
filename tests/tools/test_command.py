from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from coding_agent.models import ToolCall
from coding_agent.tools.base import ToolContext, ToolRegistry
from coding_agent.tools.command import (
    CommandRisk,
    VerificationKind,
    classify_command,
    make_command_tool,
    verification_kind_for_command,
)


@pytest.mark.parametrize(
    "command", ["git status --short", "python -m pytest -q", "Get-ChildItem"]
)
def test_classifies_read_only_commands_as_safe(command: str, tmp_path: Path) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.SAFE


@pytest.mark.parametrize(
    "command",
    [
        "Remove-Item -Recurse project",
        "git reset --hard",
        "Invoke-Expression $x",
        "powershell -EncodedCommand AAAA",
        "Get-Content C:\\Windows\\win.ini",
    ],
)
def test_classifies_dangerous_commands_as_blocked(command: str, tmp_path: Path) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


@pytest.mark.parametrize(
    "command",
    [
        "Get-Content ..\\secret.txt",
        "Get-Content ../secret.txt",
        "Get-Content \\\\server\\share\\file",
    ],
)
def test_classifies_explicit_command_path_escape_as_blocked(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


@pytest.mark.parametrize(
    "command",
    [
        "Get-Content .env",
        "gc -LiteralPath .env.local",
        "type config/.env.production",
        "cat .env",
        "rg secret .env",
    ],
)
def test_classifies_sensitive_environment_paths_as_blocked(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


@pytest.mark.parametrize(
    "command",
    [
        "Get-Content *",
        "Get-Content .e?v",
        "Get-Content [.]env",
        "Select-String secret *",
        "rg secret --hidden .",
    ],
)
def test_blocks_shell_content_readers_that_can_bypass_path_security(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


def test_blocks_shell_content_reader_even_for_public_environment_template(
    tmp_path: Path,
) -> None:
    assert classify_command("Get-Content .env.example", tmp_path) is CommandRisk.BLOCKED


@pytest.mark.parametrize(
    "command", ["Remove-Item a.txt", "git commit -m test", "uv add requests"]
)
def test_classifies_mutating_commands_for_confirmation(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.CONFIRM


@pytest.mark.parametrize(
    "command",
    [
        "Set-Location .",
        "Start-Sleep -Milliseconds 1",
        "python -c \"print('hello')\"",
    ],
)
def test_classifies_unknown_static_commands_for_confirmation(
    command: str, tmp_path: Path
) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.CONFIRM


@pytest.mark.parametrize(
    "command",
    [
        '& ("Remove"+"-Item") -Recurse project',
        "Write-Output pwned > outside.txt",
        "Get-ChildItem | Remove-Item",
        "Get-ChildItem; Remove-Item a.txt",
        "Get-Content $env:USERPROFILE\\secret.txt",
        "Get-Content ${HOME}\\secret.txt",
        "Get-Content %USERPROFILE%\\secret.txt",
        "ri -Recurse project",
    ],
)
def test_blocks_dynamic_or_composed_powershell(command: str, tmp_path: Path) -> None:
    assert classify_command(command, tmp_path) is CommandRisk.BLOCKED


def make_context(
    workspace: Path,
    *,
    approval_mode: str = "auto",
    approve: bool = True,
    timeout: int = 30,
) -> ToolContext:
    return ToolContext(workspace, approval_mode, lambda _reason: approve, timeout)


def test_command_captures_stdout(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Write-Output hello"}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.output.strip() == "hello"
    assert result.metadata["exit_code"] == 0


def test_command_returns_nonzero_exit_and_stderr(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {
                "command": "python -m pytest definitely_missing_test_file.py -q",
                "timeout_seconds": 10,
            },
        ),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "not found" in result.output.lower()
    assert result.metadata["exit_code"] != 0


def test_command_timeout_is_reported(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": "Start-Sleep -Seconds 2", "timeout_seconds": 1},
        ),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "timed out" in (result.error or "")
    assert result.metadata["timed_out"] is True


def test_denied_confirmation_does_not_run_command(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("keep", encoding="utf-8")
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Remove-Item a.txt"}),
        make_context(tmp_path, approval_mode="ask", approve=False),
    )

    assert not result.ok
    assert target.exists()


def test_blocked_command_never_runs_in_auto_mode(tmp_path: Path) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "git reset --hard"}),
        make_context(tmp_path, approval_mode="auto"),
    )

    assert not result.ok
    assert "blocked" in (result.error or "")


def test_command_cannot_read_sensitive_environment_file(tmp_path: Path) -> None:
    secret = "must-not-leak"
    (tmp_path / ".env").write_text(secret, encoding="utf-8")
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Get-Content .env"}),
        make_context(tmp_path),
    )

    assert not result.ok
    assert "blocked" in (result.error or "")
    assert secret not in result.output


def test_command_subprocess_cannot_read_api_key_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODING_AGENT_API_KEY", "must-not-leak")
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {
                "command": (
                    'python -c "import os;'
                    "print(os.getenv('CODING_AGENT_API_KEY',''))\""
                )
            },
        ),
        make_context(tmp_path),
    )

    assert result.ok
    assert "must-not-leak" not in result.output
    assert result.output == ""


def test_successful_unittest_records_structured_verification(
    tmp_path: Path,
) -> None:
    (tmp_path / "test_sample.py").write_text(
        "import unittest\n\n"
        "class SampleTest(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": "python -m unittest -v test_sample.py"},
        ),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata["verification_kind"] == "test"
    assert result.metadata["workspace_mutation_possible"] is False


@pytest.mark.parametrize(
    "command",
    [
        "python -m pytest --help",
        "python -m unittest -h",
        "Write-Output pytest",
    ],
)
def test_non_executing_or_keyword_commands_are_not_verification(
    command: str, tmp_path: Path
) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": command}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata.get("verification_kind") is None


def test_confirmed_unknown_command_records_possible_workspace_mutation(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "Set-Content source.py changed"}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata["workspace_mutation_possible"] is True


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            "uv run --no-sync python -m pytest -q",
            VerificationKind.TEST,
        ),
        ("uv run ruff check .", VerificationKind.LINT),
        ("uv run --locked pyright src", VerificationKind.TYPE_CHECK),
    ],
)
def test_recognizes_verification_inside_safe_uv_run_wrapper(
    command: str, expected: VerificationKind
) -> None:
    assert verification_kind_for_command(command) is expected


def test_ruff_exit_zero_cannot_record_successful_lint_verification() -> None:
    assert verification_kind_for_command("ruff check bad.py --exit-zero") is None


@pytest.mark.parametrize("option", ["--show-settings", "--show-files"])
def test_ruff_display_modes_cannot_record_lint_verification(
    tmp_path: Path, option: str
) -> None:
    (tmp_path / "bad.py").write_text("import os\n", encoding="utf-8")
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": f"ruff check bad.py {option}"},
        ),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.output.strip()
    assert result.metadata["verification_kind"] is None


@pytest.mark.parametrize(
    "command",
    [
        "mvn test -DskipTests",
        "mvn test -Dmaven.test.skip=true",
        "gradle test -x test",
        "gradle test --exclude-task test",
        "npm test -- --listTests",
    ],
)
def test_skipped_or_list_only_test_commands_are_not_verification(
    command: str,
) -> None:
    assert verification_kind_for_command(command) is None


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("uv run --python 3.11 python -m pytest -q", VerificationKind.TEST),
        ("uv run --isolated -- ruff check .", VerificationKind.LINT),
        ("uv run --with pytest python -m pytest -q", VerificationKind.TEST),
        (
            "uv run --directory project pyright src",
            VerificationKind.TYPE_CHECK,
        ),
        ("uv run --extra dev pytest -q", VerificationKind.TEST),
        ("uv run --group test python -m pytest -q", VerificationKind.TEST),
        ("uv run -w pytest pytest -q", VerificationKind.TEST),
        ("uv run --all-groups pyright src", VerificationKind.TYPE_CHECK),
        ("uv run --extra=dev -- pytest -q", VerificationKind.TEST),
        ("uv run --verbose pytest -q", VerificationKind.TEST),
        ("uv run -vv pytest -q", VerificationKind.TEST),
    ],
)
def test_recognizes_verification_inside_uv_wrapper_value_options(
    command: str, expected: VerificationKind
) -> None:
    assert verification_kind_for_command(command) is expected


def test_go_filter_that_executes_zero_tests_is_not_verification(
    tmp_path: Path,
) -> None:
    if shutil.which("go") is None:
        pytest.skip("Go is required for the zero-test verification regression")
    (tmp_path / "go.mod").write_text("module example.com/verify\n\ngo 1.20\n")
    (tmp_path / "main_test.go").write_text(
        "package verify\n\n"
        'import "testing"\n\n'
        'func TestFails(t *testing.T) { t.Fatal("must run") }\n',
        encoding="utf-8",
    )
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall(
            "1",
            "run_command",
            {"command": "go test -v -run NeverMatches"},
        ),
        make_context(tmp_path),
    )

    assert result.ok
    assert "no tests to run" in result.output.lower()
    assert result.metadata["verification_kind"] is None


def test_go_verbose_run_with_executed_test_records_verification(
    tmp_path: Path,
) -> None:
    if shutil.which("go") is None:
        pytest.skip("Go is required for the test-evidence regression")
    (tmp_path / "go.mod").write_text("module example.com/verify\n\ngo 1.20\n")
    (tmp_path / "main_test.go").write_text(
        'package verify\n\nimport "testing"\n\nfunc TestPasses(t *testing.T) {}\n',
        encoding="utf-8",
    )
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "go test -v"}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata["verification_kind"] == "test"


def test_go_standard_run_with_executed_test_records_verification(
    tmp_path: Path,
) -> None:
    if shutil.which("go") is None:
        pytest.skip("Go is required for the test-evidence regression")
    (tmp_path / "go.mod").write_text("module example.com/verify\n\ngo 1.20\n")
    (tmp_path / "main_test.go").write_text(
        'package verify\n\nimport "testing"\n\nfunc TestPasses(t *testing.T) {}\n',
        encoding="utf-8",
    )
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "go test"}),
        make_context(tmp_path),
    )

    assert result.ok
    assert result.metadata["verification_kind"] == "test"


def test_go_list_mode_does_not_record_verification(tmp_path: Path) -> None:
    if shutil.which("go") is None:
        pytest.skip("Go is required for the list-only verification regression")
    (tmp_path / "go.mod").write_text("module example.com/verify\n\ngo 1.20\n")
    (tmp_path / "main_test.go").write_text(
        "package verify\n\n"
        'import "testing"\n\n'
        'func TestFails(t *testing.T) { t.Fatal("must run") }\n',
        encoding="utf-8",
    )
    registry = ToolRegistry([make_command_tool()])

    result = registry.execute(
        ToolCall("1", "run_command", {"command": "go test -list ."}),
        make_context(tmp_path),
    )

    assert result.ok
    assert "TestFails" in result.output
    assert result.metadata["verification_kind"] is None
