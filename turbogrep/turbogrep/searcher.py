"""Per-file searching, mirroring the original memmap2 + regex module.

Note on "zero-copy": the Rust version memory-maps each file and slices
directly into that mapping, so splitting into lines and reporting match
byte-ranges never copies file data. Python's mmap module also memory-maps
the file (so opening a multi-gigabyte file still costs only a page-table
entry, not a heap allocation), but slicing a Python mmap object always
produces a new bytes copy, since Python has no borrowed-slice type for
byte buffers the way Rust does. This port still uses mmap for the "don't
read the whole file into a fresh buffer up front" benefit, but the
per-line and per-match copies the Rust version avoided are unavoidable
here.
"""

from __future__ import annotations

import mmap
import re
from dataclasses import dataclass, field
from pathlib import Path

from turbogrep.errors import MetadataError, MmapError, OpenFileError

# How many leading bytes to sample when guessing whether a file is binary.
BINARY_SNIFF_LEN = 8192


@dataclass
class MatchedLine:
    line_number: int
    # Raw line bytes, kept undecoded (rather than decoded to str) so that
    # match_ranges below -- which are byte offsets from the bytes regex
    # engine -- line up correctly even when the line contains multi-byte
    # UTF-8 characters. A Python str indexes by code point, not by byte,
    # so decoding first and then slicing by byte offset would misalign
    # highlighting on non-ASCII text.
    raw: bytes
    # Byte ranges into `raw` that matched the pattern. Empty for context lines.
    match_ranges: list[tuple[int, int]]
    is_context: bool


@dataclass
class FileResult:
    path: Path
    lines: list[MatchedLine] = field(default_factory=list)
    match_count: int = 0


def _looks_binary(data: bytes) -> bool:
    sample = data[:BINARY_SNIFF_LEN]
    return b"\x00" in sample


def search_file(
    path: Path,
    pattern: re.Pattern[bytes],
    before: int,
    after: int,
    allow_binary: bool,
) -> FileResult | None:
    """Searches a single file for `pattern`. Returns `None` for files that
    should be skipped (empty, or binary without --binary), and a
    `FileResult` with zero or more matches otherwise.
    """
    try:
        with open(path, "rb") as f:
            try:
                size = path.stat().st_size
            except OSError as source:
                raise MetadataError(path, source) from source

            if size == 0:
                return None

            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except OSError as source:
                raise MmapError(path, source) from source

            with mm:
                content = mm[:]
    except OSError as source:
        raise OpenFileError(path, source) from source

    if not allow_binary and _looks_binary(content):
        return None

    lines_out: list[MatchedLine] = []
    match_count = 0
    before_ring: list[tuple[int, bytes]] = []
    pending_after = 0
    last_emitted: int | None = None

    raw_lines = content.split(b"\n")
    for idx, line_bytes in enumerate(raw_lines):
        line_number = idx + 1

        if pattern.search(line_bytes) is not None:
            match_count += 1

            for ln, lb in before_ring:
                if last_emitted is None or ln > last_emitted:
                    lines_out.append(
                        MatchedLine(
                            line_number=ln,
                            raw=lb,
                            match_ranges=[],
                            is_context=True,
                        )
                    )
                    last_emitted = ln

            ranges = [(m.start(), m.end()) for m in pattern.finditer(line_bytes)]
            lines_out.append(
                MatchedLine(
                    line_number=line_number,
                    raw=line_bytes,
                    match_ranges=ranges,
                    is_context=False,
                )
            )
            last_emitted = line_number
            pending_after = after

        elif pending_after > 0:
            lines_out.append(
                MatchedLine(
                    line_number=line_number,
                    raw=line_bytes,
                    match_ranges=[],
                    is_context=True,
                )
            )
            last_emitted = line_number
            pending_after -= 1

        if before > 0:
            before_ring.append((line_number, line_bytes))
            if len(before_ring) > before:
                before_ring.pop(0)

    if match_count == 0:
        return FileResult(path=path, lines=[], match_count=0)

    return FileResult(path=path, lines=lines_out, match_count=match_count)
