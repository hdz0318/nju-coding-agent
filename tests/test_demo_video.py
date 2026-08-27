from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from coding_agent.agent import SYSTEM_PROMPT
from coding_agent.models import Message, Role, ToolCall
from coding_agent.session import SessionStore, message_to_dict
from scripts.render_demo_video import _load_evidence, _probe_duration

DEMO_TASK = (
    "先查看工作区并阅读 calculator.py。只修改 calculator.py，修复 add 函数，"
    "使现有测试通过，并禁止修改测试文件。使用 python -m unittest -v "
    "test_calculator.py 运行测试，并且只能根据真实成功输出总结。"
)
FINAL_CALCULATOR = (
    "def add(a: int, b: int) -> int:\n"
    '    """Return the sum of two integers."""\n'
    "    return a + b\n"
)


def _make_repository(
    tmp_path: Path, *, include_assistants: bool = True
) -> tuple[Path, str]:
    repository = tmp_path / "repository"
    workspace = repository / "tmp" / "demo-workspace"
    example = repository / "examples" / "buggy-calculator"
    workspace.mkdir(parents=True)
    example.mkdir(parents=True)
    source_fixture = (
        Path(__file__).parents[1]
        / "examples"
        / "buggy-calculator"
        / "test_calculator.py"
    )
    shutil.copy2(source_fixture, example / "test_calculator.py")
    shutil.copy2(source_fixture, workspace / "test_calculator.py")
    (workspace / "calculator.py").write_text(FINAL_CALCULATOR, encoding="utf-8")

    session = SessionStore(workspace).create()
    session.append(
        "started",
        {
            "task": DEMO_TASK,
            "workspace": str(workspace.resolve()),
            "max_steps": 12,
            "model": "qwen3:8b",
        },
    )
    session.append(
        "message", {"message": message_to_dict(Message(Role.SYSTEM, SYSTEM_PROMPT))}
    )
    session.append(
        "message", {"message": message_to_dict(Message(Role.USER, DEMO_TASK))}
    )
    calls = (
        ToolCall("list", "list_files", {"path": ".", "depth": 1}),
        ToolCall(
            "read",
            "read_file",
            {"path": "calculator.py", "start_line": 1, "end_line": 100},
        ),
        ToolCall(
            "write",
            "write_file",
            {"path": "calculator.py", "content": FINAL_CALCULATOR},
        ),
        ToolCall(
            "test",
            "run_command",
            {
                "command": "python -m unittest -v test_calculator.py",
                "timeout_seconds": 10,
            },
        ),
    )
    outputs = (
        ("calculator.py\ntest_calculator.py", {"entries": 2}),
        ("1: def add(a: int, b: int) -> int:\n3:     return a - b", {}),
        ("wrote calculator.py", {"path": "calculator.py"}),
        (
            "FORGED\nRan 1 test in 0.000s\nOK",
            {"exit_code": 0, "verification_kind": "test"},
        ),
    )
    for call, (output, metadata) in zip(calls, outputs, strict=True):
        if include_assistants:
            session.append(
                "message",
                {
                    "message": message_to_dict(
                        Message(Role.ASSISTANT, None, tool_calls=(call,))
                    )
                },
            )
        tool_content = json.dumps(
            {"ok": True, "output": output, "error": None, "metadata": metadata}
        )
        session.append(
            "message",
            {
                "message": message_to_dict(
                    Message(
                        Role.TOOL,
                        tool_content,
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
            },
        )
    session.append(
        "message",
        {"message": message_to_dict(Message(Role.ASSISTANT, "complete"))},
    )
    session.append("completed", {"steps": 5, "final_text": "complete"})
    return repository, session.session_id


def test_evidence_rejects_session_id_path_traversal(tmp_path: Path) -> None:
    repository, _session_id = _make_repository(tmp_path)

    with pytest.raises(ValueError, match="session ID"):
        _load_evidence(repository, "../../forged")


def test_evidence_rejects_tool_results_without_matching_assistant_calls(
    tmp_path: Path,
) -> None:
    repository, session_id = _make_repository(tmp_path, include_assistants=False)

    with pytest.raises(ValueError, match=r"assistant|ordering|pair"):
        _load_evidence(repository, session_id)


def test_evidence_binds_protected_test_to_trusted_hash(tmp_path: Path) -> None:
    repository, session_id = _make_repository(tmp_path)
    forged_test = "import unittest\n# both copies were changed\n"
    for path in (
        repository / "examples" / "buggy-calculator" / "test_calculator.py",
        repository / "tmp" / "demo-workspace" / "test_calculator.py",
    ):
        path.write_text(forged_test, encoding="utf-8")

    with pytest.raises(ValueError, match="protected test"):
        _load_evidence(repository, session_id)


def test_evidence_accepts_equivalent_crlf_test_fixture(tmp_path: Path) -> None:
    repository, session_id = _make_repository(tmp_path)
    for path in (
        repository / "examples" / "buggy-calculator" / "test_calculator.py",
        repository / "tmp" / "demo-workspace" / "test_calculator.py",
    ):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(content.replace(b"\n", b"\r\n"))

    _tools, verification_output = _load_evidence(repository, session_id)

    assert "Ran 1 test" in verification_output


def test_evidence_uses_independent_unittest_output(tmp_path: Path) -> None:
    repository, session_id = _make_repository(tmp_path)

    _tools, verification_output = _load_evidence(repository, session_id)

    assert "FORGED" not in verification_output
    assert "Ran 1 test" in verification_output
    assert "OK" in verification_output


def test_media_probe_timeout_reports_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media.wav"
    media.write_bytes(b"placeholder")

    def timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("ffprobe", 1)

    monkeypatch.setattr(subprocess, "run", timeout)

    with pytest.raises(ValueError, match=r"ffprobe.*timeout"):
        _probe_duration(media)
