from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from PIL import Image, ImageDraw, ImageFont

from coding_agent.agent import SYSTEM_PROMPT
from coding_agent.context import ContextInvariantError, Conversation
from coding_agent.models import Message, Role, ToolCall
from coding_agent.session import SessionStore

WIDTH = 1920
HEIGHT = 1080
BACKGROUND = "#07111f"
PANEL = "#0d1b2d"
PANEL_ALT = "#10243a"
TEXT = "#edf7ff"
MUTED = "#9db2c7"
CYAN = "#4dd7ff"
GREEN = "#5ee6a8"
AMBER = "#ffc96b"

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
_PROTECTED_TEST_SHA256 = (
    "8589796360f580f867da235f7140ca3d8138963c1533b222e689ce0be7876084"
)
_EXPECTED_MODEL = "qwen3:8b"


@dataclass(frozen=True, slots=True)
class Slide:
    title: str
    subtitle: str
    left_title: str
    left_lines: tuple[str, ...]
    right_title: str
    right_lines: tuple[str, ...]
    duration: float


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(
        text,
        width=width,
        replace_whitespace=False,
        drop_whitespace=True,
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def _draw_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    lines: tuple[str, ...],
    *,
    title_font: ImageFont.FreeTypeFont,
    body_font: ImageFont.FreeTypeFont,
    code_font: ImageFont.FreeTypeFont,
) -> None:
    draw.rounded_rectangle(box, radius=24, fill=PANEL, outline="#1d3953", width=2)
    x1, y1, x2, y2 = box
    draw.text((x1 + 40, y1 + 32), title, fill=CYAN, font=title_font)
    draw.line((x1 + 40, y1 + 92, x2 - 40, y1 + 92), fill="#21425f", width=2)
    y = y1 + 126
    for raw_line in lines:
        is_code = raw_line.startswith(">")
        clean = raw_line[1:].lstrip() if is_code else raw_line
        font = code_font if is_code else body_font
        color = GREEN if is_code else TEXT
        for line in _wrap(clean, 41 if is_code else 34):
            if y > y2 - 54:
                draw.text((x1 + 40, y), "…", fill=AMBER, font=body_font)
                return
            draw.text((x1 + 40, y), line, fill=color, font=font)
            y += 46 if is_code else 52
        y += 10


def render_slide(slide: Slide, output: Path, index: int, count: int) -> None:
    regular = "C:/Windows/Fonts/msyh.ttc"
    bold = "C:/Windows/Fonts/msyhbd.ttc"
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    eyebrow_font = _font(bold, 28)
    title_font = _font(bold, 56)
    subtitle_font = _font(regular, 30)
    card_title_font = _font(bold, 34)
    body_font = _font(regular, 34)
    code_font = _font(regular, 31)
    footer_font = _font(regular, 23)

    draw.text(
        (80, 50),
        "NJU SOFTWARE ENGINEERING · CODING AGENT",
        fill=CYAN,
        font=eyebrow_font,
    )
    draw.text((80, 104), slide.title, fill=TEXT, font=title_font)
    draw.text((82, 180), slide.subtitle, fill=MUTED, font=subtitle_font)
    _draw_card(
        draw,
        (80, 254, 932, 938),
        slide.left_title,
        slide.left_lines,
        title_font=card_title_font,
        body_font=body_font,
        code_font=code_font,
    )
    _draw_card(
        draw,
        (988, 254, 1840, 938),
        slide.right_title,
        slide.right_lines,
        title_font=card_title_font,
        body_font=body_font,
        code_font=code_font,
    )
    progress_width = int(1760 * (index + 1) / count)
    draw.rounded_rectangle((80, 982, 1840, 994), radius=6, fill="#16324b")
    draw.rounded_rectangle((80, 982, 80 + progress_width, 994), radius=6, fill=GREEN)
    draw.text(
        (80, 1015),
        "何东泽 · github.com/hdz0318/nju-coding-agent",
        fill=MUTED,
        font=footer_font,
    )
    page = f"{index + 1:02d} / {count:02d}"
    page_width = draw.textlength(page, font=footer_font)
    draw.text((1840 - page_width, 1015), page, fill=MUTED, font=footer_font)
    image.save(output, format="PNG", optimize=True)


def _load_evidence(
    repository: Path, session_id: str
) -> tuple[list[dict[str, Any]], str]:
    workspace = repository / "tmp" / "demo-workspace"
    session = SessionStore(workspace).open(session_id)
    session_path = session.path
    events = list(session.load_events().events)
    if not events or events[-1].get("event") != "completed":
        raise ValueError("the selected live session did not complete")

    started_events = [event for event in events if event.get("event") == "started"]
    if len(started_events) != 1:
        raise ValueError("live session must contain exactly one started event")
    started_payload = started_events[0].get("payload")
    if not isinstance(started_payload, dict):
        raise ValueError("live session started payload is invalid")
    if started_payload.get("task") != DEMO_TASK:
        raise ValueError("live session task does not match the recorded demo")
    if started_payload.get("workspace") != str(workspace.resolve()):
        raise ValueError("live session workspace does not match the demo workspace")
    if started_payload.get("model") != _EXPECTED_MODEL:
        raise ValueError("live session model does not match qwen3:8b")

    messages = session.load_messages()
    try:
        Conversation.from_messages(messages, 1_000_000)
    except ContextInvariantError as error:
        raise ValueError(f"live session message ordering is invalid: {error}") from None
    if len(messages) < 3 or messages[0] != Message(Role.SYSTEM, SYSTEM_PROMPT):
        raise ValueError("live session system prompt does not match the agent")
    if messages[1] != Message(Role.USER, DEMO_TASK):
        raise ValueError("live session user task does not match the recorded demo")

    calculator = (workspace / "calculator.py").read_text(encoding="utf-8")
    if calculator != FINAL_CALCULATOR:
        raise ValueError("calculator does not exactly match the verified fix")
    source_test = repository / "examples" / "buggy-calculator" / "test_calculator.py"
    demo_test = workspace / "test_calculator.py"
    source_hash = _canonical_text_sha256(source_test)
    demo_hash = _canonical_text_sha256(demo_test)
    if source_hash != _PROTECTED_TEST_SHA256 or demo_hash != _PROTECTED_TEST_SHA256:
        raise ValueError("the protected test file does not match its trusted SHA-256")

    tools: list[dict[str, Any]] = []
    pending: list[ToolCall] = []
    observed_calls: list[ToolCall] = []
    for message in messages:
        if message.role is Role.ASSISTANT and message.tool_calls:
            if pending:
                raise ValueError(
                    "assistant tool calls overlap an unfinished tool group"
                )
            pending.extend(message.tool_calls)
            observed_calls.extend(message.tool_calls)
            continue
        if message.role is not Role.TOOL:
            if pending:
                raise ValueError("assistant/tool ordering is incomplete")
            continue
        if not pending:
            raise ValueError("tool result has no matching assistant call")
        call = pending.pop(0)
        if message.tool_call_id != call.id or message.name != call.name:
            raise ValueError("assistant/tool pair ID or name does not match")
        result: object = json.loads(message.content or "{}")
        if not isinstance(result, dict) or not isinstance(result.get("metadata"), dict):
            raise ValueError("tool result payload is incomplete")
        record = {
            "name": call.name,
            "ok": result.get("ok") is True,
            "output": str(result.get("output", "")),
            "metadata": cast(dict[str, Any], result["metadata"]),
        }
        tools.append(record)
    if pending:
        raise ValueError("assistant/tool ordering ends with pending calls")

    expected_prefix = (
        ToolCall("list", "list_files", {"path": ".", "depth": 1}),
        ToolCall(
            "read",
            "read_file",
            {"path": "calculator.py", "start_line": 1, "end_line": 100},
        ),
    )
    expected_mutations = (
        (
            "write_file",
            {"path": "calculator.py", "content": FINAL_CALCULATOR},
        ),
        (
            "replace_in_file",
            {
                "path": "calculator.py",
                "old": "    return a - b",
                "new": "    return a + b",
                "expected_replacements": 1,
            },
        ),
    )
    expected_final = (
        ToolCall(
            "test",
            "run_command",
            {
                "command": "python -m unittest -v test_calculator.py",
                "timeout_seconds": 10,
            },
        ),
    )
    observed_names_and_arguments = [
        (call.name, call.arguments) for call in observed_calls
    ]
    common_prefix = [(call.name, call.arguments) for call in expected_prefix]
    common_final = [(call.name, call.arguments) for call in expected_final]
    valid_sequences = [
        [*common_prefix, mutation, *common_final] for mutation in expected_mutations
    ]
    if observed_names_and_arguments not in valid_sequences or not all(
        tool["ok"] for tool in tools
    ):
        raise ValueError("live tool sequence does not match the verified run")
    run_metadata = cast(dict[str, Any], tools[-1]["metadata"])
    if (
        run_metadata.get("exit_code") != 0
        or run_metadata.get("verification_kind") != "test"
    ):
        raise ValueError("live run_command lacks structured test verification")

    independent = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "test_calculator.py"],
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    verification_output = "\n".join(
        part.rstrip()
        for part in (independent.stdout, independent.stderr)
        if part.rstrip()
    )
    if (
        independent.returncode != 0
        or "Ran 1 test" not in verification_output
        or not any(line.strip() == "OK" for line in verification_output.splitlines())
    ):
        raise ValueError("independent unittest verification failed")
    raw = session_path.read_text(encoding="utf-8")
    if "local-placeholder" in raw:
        raise ValueError("session trace contains the local credential placeholder")
    if len(events) != 13:
        raise ValueError("live session must contain the expected 13 evidence events")
    return tools, verification_output


def _canonical_text_sha256(path: Path) -> str:
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def _slides(
    session_id: str,
    verification_output: str,
    mutation_tool: str,
    project_test_count: int,
) -> list[Slide]:
    short_session = session_id[:8]
    test_lines: tuple[str, ...] = tuple(
        f"> {line}"
        for line in (
            "test_add_positive_numbers ... ok",
            "----------------------------------------",
            *(
                raw
                for raw in verification_output.splitlines()
                if raw.startswith("Ran ") or raw.strip() == "OK"
            ),
        )
    )
    return [
        Slide(
            "从零实现一个编程智能体",
            "不使用 Agent 框架 · 核心循环、工具和上下文均自行实现",
            "提交信息",
            (
                "作者：何东泽",
                "公开仓库：nju-coding-agent",
                "语言：Python 3.11",
                "模型接口：OpenAI 兼容 HTTP",
            ),
            "三项要求",
            (
                "公开 Git 仓库与完整增量历史",
                "README.txt：运行方法与特色",
                "两分钟以内真实任务演示",
                "> 本视频由真实会话证据生成",
            ),
            10,
        ),
        Slide(
            "核心架构：模型决策，本地执行",
            "模型只返回文本与 tool calls，所有副作用发生在受控工作区",
            "一次循环",
            (
                "1. 发送任务、历史与工具 Schema",
                "2. 严格解析多个 tool calls",
                "3. 本地执行并回填原始 call ID",
                "4. 压缩完整 assistant/tool 原子组",
                "5. 满足证据门槛后才允许完成",
            ),
            "自行实现的模块",
            (
                "provider：HTTP、重试、协议校验",
                "agent：调度、熔断、终止条件",
                "tools：文件、搜索、精确替换、命令",
                "context：预算与原子组压缩",
                "session：脱敏 JSONL 与恢复",
            ),
            12,
        ),
        Slide(
            "真实任务：修复计算器",
            "演示工作区在运行前重置，测试文件禁止修改",
            "用户任务",
            (
                "阅读 calculator.py 与测试文件",
                "只修改 calculator.py",
                "修复 add，使现有测试通过",
                "运行 python -m unittest -v",
                "只能根据真实成功输出总结",
            ),
            "运行前状态",
            (
                "> def add(a: int, b: int) -> int:",
                ">     return a - b",
                "现有测试：add(2, 3) == 5",
                "初始结果：-1 != 5",
                "会话：" + short_session,
            ),
            12,
        ),
        Slide(
            "真实 Agent 运行轨迹",
            "本机 Ollama qwen3:8b · OpenAI /v1/chat/completions · tools",
            "终端事件",
            (
                "> tool list_files",
                "> result list_files: ok",
                "> tool read_file",
                "> result read_file: ok",
                f"> tool {mutation_tool}",
                f"> result {mutation_tool}: ok",
                "> tool run_command",
                "> result run_command: ok",
            ),
            "协议顺序",
            (
                "assistant(list_files) → tool(ok)",
                "assistant(read_file) → tool(ok)",
                f"assistant({mutation_tool}) → tool(ok)",
                "assistant(run_command) → tool(ok)",
                "assistant(final) → completed",
                "JSONL 共 13 个事件，凭据未出现",
            ),
            14,
        ),
        Slide(
            "模型读取真实代码并完成修改",
            "文件工具只接受 workspace 相对路径，敏感目录和联接越界会拒绝",
            "read_file 返回",
            (
                "> 1: def add(a: int, b: int) -> int:",
                '> 2:     """Return the sum..."""',
                "> 3:     return a - b",
                "模型看到行号与真实旧内容后再编辑",
            ),
            f"{mutation_tool} 后",
            (
                "> def add(a: int, b: int) -> int:",
                '>     """Return the sum of two integers."""',
                ">     return a + b",
                "测试文件 SHA-256 与初始夹具一致",
                "没有通过修改测试制造成功",
            ),
            14,
        ),
        Slide(
            "验证证据：unittest 真实通过",
            "写入代码会产生验证债务，成功验证命令是正常完成的必要条件",
            "run_command 输出",
            test_lines,
            "独立复核",
            (
                "退出码：0",
                "运行测试：1",
                "失败测试：0",
                "测试文件哈希：未变化",
                "终止事件：completed",
                "> 结果不是模型口头自证",
            ),
            14,
        ),
        Slide(
            "可靠性与安全边界",
            "应用层风险降低，不宣称 PowerShell 是 OS 沙箱",
            "可靠性",
            (
                "最大轮数与三次重复调用熔断",
                "失败工具后禁止直接口头完成",
                "写入后必须成功测试/构建/lint/type-check",
                "重复 tool ID 与损坏恢复历史会拒绝",
                "命令超时、输入/输出和目录项有上限",
            ),
            "安全",
            (
                "safe 明确许可，未知命令 confirm",
                "动态调用、重定向、拼接与越界 blocked",
                "子进程剥离 key/token/secret 等变量",
                "JSONL 按字段、格式和配置值脱敏",
                "默认 ask，重要项目仍建议容器隔离",
            ),
            12,
        ),
        Slide(
            "项目已完成并可复现",
            "完整设计、实施计划、测试、演示脚本与增量提交历史均在公开仓库",
            "本地验收",
            (
                "> scripts/verify.ps1",
                f"{project_test_count} tests passed",
                "Ruff format/check：通过",
                "Pyright：0 errors",
                "普通 wheel 安装：通过",
                "README.txt：1000 汉字内",
            ),
            "公开仓库",
            (
                "> github.com/hdz0318/nju-coding-agent",
                "核心逻辑未使用 Agent 框架或 SDK",
                "真实模型：qwen3:8b (tools)",
                "视频：H.264/AAC，少于 120 秒",
                "> 谢谢老师观看",
            ),
            10,
        ),
    ]


def _narration() -> str:
    return (
        "大家好，我是何东泽。这是我为南京大学软件工程专业推免考核独立实现的编程智能体。"
        "项目没有使用任何 Agent 框架。模型只负责决定下一步，"
        "HTTP 通信、工具解析、本地执行、"
        "上下文压缩、终止条件和错误处理都由我自行编写。"
        "这次真实任务是修复一个计算器。测试文件明确禁止修改。"
        "运行前 add 错把加法写成减法，现有测试会失败。"
        "画面中的会话来自本机 qwen3 八 B 模型。"
        "Agent 依次列目录、读取源文件、写入修复，"
        "再运行 Python 标准库 unittest。"
        "每个工具结果都通过原始 tool call ID 回填，"
        "所以模型看到的是真实文件和命令输出。"
        "最终 run command 返回一项测试通过，独立复核也得到 OK，"
        "并且测试文件哈希与初始夹具完全一致。"
        "我还加入了验证债务：只要写入代码，或者验证命令失败，"
        "模型就不能靠一句完成直接退出。"
        "必须取得成功的测试、构建、lint 或类型检查证据。"
        "安全方面，文件只能位于工作区。敏感目录、符号链接越界、"
        "动态 PowerShell、重定向和命令拼接会被拒绝。"
        "子进程会剥离常见凭据环境变量，会话记录也会脱敏。这里是应用层防护，不等同于操作系统沙箱。"
        "项目通过全部自动化测试、Ruff 和 Pyright，"
        "并使用普通 wheel 在中文路径下完成安装验收。"
        "完整设计、代码和增量提交历史都在公开仓库。谢谢老师观看。"
    )


def _probe_duration(path: Path) -> float:
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("ffprobe timeout while probing media") from None
    return float(completed.stdout.strip())


def _verify_project(repository: Path) -> int:
    completed = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repository / "scripts" / "verify.ps1"),
        ],
        cwd=repository,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    combined = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    match = re.search(r"\b(\d+) passed\b", combined)
    required_markers = (
        "All checks passed!",
        "0 errors, 0 warnings, 0 informations",
        "README.txt: PASS",
        "Wheel smoke: PASS",
    )
    if (
        completed.returncode != 0
        or match is None
        or not all(marker in combined for marker in required_markers)
    ):
        raise ValueError("full project verification failed before video rendering")
    return int(match.group(1))


def render_video(repository: Path, session_id: str, output: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe are required")
    tools, verification_output = _load_evidence(repository, session_id)
    project_test_count = _verify_project(repository)
    mutation_tool = str(tools[2]["name"])
    slides = _slides(session_id, verification_output, mutation_tool, project_test_count)
    temporary_root = repository / "tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="video-render-", dir=temporary_root))

    frame_paths: list[Path] = []
    for index, slide in enumerate(slides):
        frame = work / f"slide-{index + 1:02d}.png"
        render_slide(slide, frame, index, len(slides))
        frame_paths.append(frame)

    narration_path = work / "narration.txt"
    narration_path.write_text(_narration(), encoding="utf-8")
    audio_path = work / "narration.wav"
    try:
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(repository / "scripts" / "synthesize_narration.ps1"),
                "-TextPath",
                str(narration_path),
                "-OutputPath",
                str(audio_path),
            ],
            timeout=120,
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("narration synthesis timeout") from None
    audio_duration = _probe_duration(audio_path)
    fixed_duration = sum(slide.duration for slide in slides[:-1])
    total_duration = max(sum(slide.duration for slide in slides), audio_duration + 2)
    if total_duration > 116:
        raise ValueError(f"narration is too long: {audio_duration:.3f} seconds")
    final_duration = total_duration - fixed_duration

    concat_path = work / "slides.txt"
    concat_lines: list[str] = []
    for index, (slide, frame) in enumerate(zip(slides, frame_paths, strict=True)):
        duration = final_duration if index == len(slides) - 1 else slide.duration
        normalized = frame.resolve().as_posix().replace("'", "'\\''")
        concat_lines.extend((f"file '{normalized}'", f"duration {duration:.3f}"))
    final_normalized = frame_paths[-1].resolve().as_posix().replace("'", "'\\''")
    concat_lines.append(f"file '{final_normalized}'")
    concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-i",
                str(audio_path),
                "-vf",
                "fps=30,format=yuv420p",
                "-af",
                "apad",
                "-t",
                f"{total_duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                "-y",
                str(output),
            ],
            timeout=180,
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("ffmpeg video rendering timeout") from None
    rendered_duration = _probe_duration(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "duration_seconds": rendered_duration,
                "size_bytes": output.stat().st_size,
                "audio_seconds": audio_duration,
                "slides": len(slides),
            },
            ensure_ascii=False,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render the verified demo video")
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    render_video(
        arguments.repository.resolve(),
        str(arguments.session_id),
        arguments.output.resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
