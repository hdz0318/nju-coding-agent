from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.check_submission import (
    SubmissionValidationError,
    count_han_characters,
    validate_readme,
    validate_video,
)

VALID_README = """仓库地址：https://github.com/hdz0318/nju-coding-agent
如何运行：安装 Python 3.11，设置环境变量后执行 coding-agent run。
特色功能：自研循环、本地工具、上下文压缩、安全策略和会话恢复。
其它说明：项目未使用 Agent 框架，凭据不会写入仓库。
"""


def test_count_han_characters_ignores_ascii() -> None:
    assert count_han_characters("中文abc123") == 2


def test_readme_accepts_compliant_text(tmp_path: Path) -> None:
    path = tmp_path / "README.txt"
    path.write_text(VALID_README, encoding="utf-8")

    result = validate_readme(path)

    assert result.han_characters < 1_000
    assert result.repository_url == "https://github.com/hdz0318/nju-coding-agent"


def test_readme_rejects_more_than_1000_han_characters(tmp_path: Path) -> None:
    path = tmp_path / "README.txt"
    path.write_text(VALID_README + "汉" * 1_001, encoding="utf-8")

    with pytest.raises(SubmissionValidationError, match="1000"):
        validate_readme(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            VALID_README.replace("https://github.com/hdz0318/nju-coding-agent", "无"),
            "仓库",
        ),
        (VALID_README.replace("其它说明：", ""), "其它说明"),
        (VALID_README + "\nAuthorization: Bearer abcdefghijklmnop", "凭据"),
        (VALID_README + "\nsk-abcdefghijklmnopqrstuvwxyz123456", "凭据"),
    ],
)
def test_readme_rejects_missing_fields_or_credentials(
    tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "README.txt"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(SubmissionValidationError, match=message):
        validate_readme(path)


def make_test_video(path: Path, duration_seconds: float) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required for media validation tests")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=16x16:r=1",
            "-t",
            str(duration_seconds),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ],
        check=True,
    )


def test_video_accepts_real_mp4_under_limits(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    make_test_video(video, 1)

    result = validate_video(video)

    assert result.size_bytes > 0
    assert 0 < result.duration_seconds <= 1.1


def test_video_rejects_invalid_file_renamed_mp4(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"not a video")

    with pytest.raises(SubmissionValidationError, match="有效 MP4"):
        validate_video(video)


def test_video_rejects_container_with_undecodable_video_payload(
    tmp_path: Path,
) -> None:
    video = tmp_path / "corrupt.mp4"
    make_test_video(video, 1)
    payload = bytearray(video.read_bytes())
    marker = payload.find(b"mdat")
    assert marker >= 0
    payload[marker + 4 :] = b"\x00" * (len(payload) - marker - 4)
    video.write_bytes(payload)

    with pytest.raises(SubmissionValidationError, match=r"解码|视频帧"):
        validate_video(video)


def test_video_rejects_duration_over_two_minutes(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    make_test_video(video, 121)

    with pytest.raises(SubmissionValidationError, match="120"):
        validate_video(video)


def test_video_rejects_wrong_extension(tmp_path: Path) -> None:
    video = tmp_path / "demo.mov"
    video.write_bytes(b"small")

    with pytest.raises(SubmissionValidationError, match="mp4"):
        validate_video(video)


def test_video_rejects_file_over_200_mb(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    with video.open("wb") as stream:
        stream.truncate(200 * 1024 * 1024 + 1)

    with pytest.raises(SubmissionValidationError, match="200"):
        validate_video(video)


def test_video_uses_decimal_200_mb_limit(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    with video.open("wb") as stream:
        stream.truncate(200_000_001)

    with pytest.raises(SubmissionValidationError, match="200 MB"):
        validate_video(video)
