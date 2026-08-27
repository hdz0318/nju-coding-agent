from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_MAX_HAN_CHARACTERS = 1_000
_MAX_VIDEO_BYTES = 200 * 1024 * 1024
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
        raise SubmissionValidationError(f"视频大小为 {size} 字节，超过 200 MiB 限制")
    return VideoValidation(size)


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
            print(f"Video: PASS ({video.size_bytes} bytes)")
    except SubmissionValidationError as error:
        print(f"FAIL: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
