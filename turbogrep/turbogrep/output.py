"""Result formatting and printing, mirroring the original colored + crossbeam-channel module."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Union

from turbogrep.searcher import FileResult

RED_BOLD = b"\x1b[1;31m"
MAGENTA_BOLD = "\x1b[1;35m"
RESET = "\x1b[0m"
RESET_B = b"\x1b[0m"


@dataclass
class ResultMessage:
    result: FileResult


@dataclass
class ErrorMessage:
    path: Path
    detail: str


Message = Union[ResultMessage, ErrorMessage]


@dataclass
class PrintOptions:
    count_only: bool
    show_line_numbers: bool
    use_color: bool


@dataclass
class RunStats:
    files_matched: int = 0
    files_errored: int = 0
    total_matches: int = 0


def _highlight(raw: bytes, ranges: list[tuple[int, int]], use_color: bool) -> str:
    """Wraps each matched byte range in ANSI red/bold, then decodes once at
    the end. Operating on bytes (not the decoded str) keeps the byte
    offsets from the regex engine aligned correctly even when the line
    contains multi-byte UTF-8 characters.
    """
    if not use_color or not ranges:
        return raw.decode("utf-8", errors="replace")

    out = bytearray()
    cursor = 0

    for start, end in ranges:
        if start < cursor or end > len(raw) or start > end:
            continue  # defensive: skip a malformed range rather than crash
        out += raw[cursor:start]
        out += RED_BOLD
        out += raw[start:end]
        out += RESET_B
        cursor = end
    out += raw[cursor:]

    return bytes(out).decode("utf-8", errors="replace")


def run_printer(messages: Iterable[Message], opts: PrintOptions) -> RunStats:
    """Consumes messages and writes results to stdout as they arrive."""
    stats = RunStats()

    for message in messages:
        if isinstance(message, ErrorMessage):
            stats.files_errored += 1
            label = f"{RED_BOLD.decode()}error:{RESET}" if opts.use_color else "error:"
            print(f"{label} {message.path}: {message.detail}", file=sys.stderr)
            continue

        result = message.result
        if result.match_count == 0:
            continue
        stats.files_matched += 1
        stats.total_matches += result.match_count

        path_str = str(result.path)
        path_display = f"{MAGENTA_BOLD}{path_str}{RESET}" if opts.use_color else path_str

        if opts.count_only:
            print(f"{path_display}:{result.match_count}")
            continue

        for line in result.lines:
            separator = "-" if line.is_context else ":"
            body = _highlight(line.raw, line.match_ranges, opts.use_color)

            if opts.show_line_numbers:
                print(f"{path_display}{separator}{line.line_number}{separator}{body}")
            else:
                print(f"{path_display}{separator}{body}")

    return stats
