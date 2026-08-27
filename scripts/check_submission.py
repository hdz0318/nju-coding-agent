from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_MAX_HAN_CHARACTERS = 1_000
_MAX_VIDEO_BYTES = 200_000_000
_REPOSITORY_URL = re.compile(
    r"https://(?:github\.com|gitee\.com)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
)
_HAN_CHARACTER = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CREDENTIAL_PATTERNS = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{12,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(
        r"(?:api[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{12,}",
        re.IGNORECASE,
    ),
)
_REQUIRED_LABELS = ("仓库地址", "如何运行", "特色功能", "其它说明")


class SubmissionValidationError(ValueError):
    """Raised when a required submission artifact violates the rules."""


@dataclass(frozen=True, slots=True)
class ReadmeValidation:
    han_characters: int
    repository_url: str


@dataclass(frozen=True, slots=True)
class VideoValidation:
    size_bytes: int
    duration_seconds: float


def count_han_characters(text: str) -> int:
    return len(_HAN_CHARACTER.findall(text))


def validate_readme(path: Path) -> ReadmeValidation:
    if not path.is_file():
        raise SubmissionValidationError(f"README.txt 不存在：{path}")
    text = path.read_text(encoding="utf-8")
    han_characters = count_han_characters(text)
    if han_characters > _MAX_HAN_CHARACTERS:
        raise SubmissionValidationError(
            f"README.txt 含 {han_characters} 个汉字，超过 1000 汉字限制"
        )
    missing = [label for label in _REQUIRED_LABELS if label not in text]
    if missing:
        raise SubmissionValidationError(f"README.txt 缺少栏目：{', '.join(missing)}")
    url_match = _REPOSITORY_URL.search(text)
    if url_match is None:
        raise SubmissionValidationError("README.txt 缺少有效公开仓库地址")
    if any(pattern.search(text) for pattern in _CREDENTIAL_PATTERNS):
        raise SubmissionValidationError("README.txt 疑似包含 API 凭据")
    return ReadmeValidation(han_characters, url_match.group(0).removesuffix(".git"))


def validate_video(path: Path) -> VideoValidation:
    if not path.is_file():
        raise SubmissionValidationError(f"视频不存在：{path}")
    if path.suffix.lower() != ".mp4":
        raise SubmissionValidationError("视频必须为 mp4 格式")
    size = path.stat().st_size
    if size > _MAX_VIDEO_BYTES:
        raise SubmissionValidationError(f"视频大小为 {size} 字节，超过 200 MB 限制")
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if ffprobe is None or ffmpeg is None:
        raise SubmissionValidationError("无法验证视频：系统未安装 ffprobe/ffmpeg")
    try:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=format_name,duration:stream=codec_type,codec_name",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise SubmissionValidationError("视频探测超时") from None
    if completed.returncode != 0:
        raise SubmissionValidationError("视频不是有效 MP4 文件")
    try:
        probe: object = json.loads(completed.stdout)
        if not isinstance(probe, dict):
            raise ValueError
        format_value = probe.get("format")
        streams_value = probe.get("streams")
        if not isinstance(format_value, dict) or not isinstance(streams_value, list):
            raise ValueError
        format_name = format_value.get("format_name")
        duration_value = format_value.get("duration")
        if not isinstance(format_name, str) or "mp4" not in format_name.split(","):
            raise ValueError
        if not any(
            isinstance(stream, dict) and stream.get("codec_type") == "video"
            for stream in streams_value
        ):
            raise ValueError
        duration = float(duration_value)
    except (TypeError, ValueError, json.JSONDecodeError):
        raise SubmissionValidationError("视频不是有效 MP4 文件") from None
    if not math.isfinite(duration) or duration <= 0:
        raise SubmissionValidationError("视频时长无效")
    if duration > 120:
        raise SubmissionValidationError(
            f"视频时长为 {duration:.3f} 秒，超过 120 秒限制"
        )
    try:
        decoded = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise SubmissionValidationError("视频帧解码超时") from None
    if decoded.returncode != 0:
        raise SubmissionValidationError("视频帧无法解码")
    return VideoValidation(size, duration)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate NJU submission artifacts")
    parser.add_argument("--readme", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    arguments = parser.parse_args(argv)
    try:
        readme = validate_readme(arguments.readme)
        print(
            f"README.txt: PASS ({readme.han_characters} Han characters, "
            f"{readme.repository_url})"
        )
        if arguments.video is not None:
            video = validate_video(arguments.video)
            print(
                f"Video: PASS ({video.size_bytes} bytes, "
                f"{video.duration_seconds:.3f} seconds)"
            )
    except SubmissionValidationError as error:
        print(f"FAIL: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
