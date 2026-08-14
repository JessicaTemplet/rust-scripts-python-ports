"""Walks a file or directory (respecting .gitignore, same idea as
ripgrep), and builds a .bsg index incrementally: a file whose content
hash matches what's already in the previous index is copied forward
untouched -- no re-embedding, no model call -- and only new or changed
files actually go through the embedder.

Deliberately generic over TextEmbedder rather than tied to any specific
model, so the reuse-vs-reembed decision logic (the part actually worth
testing carefully) can be tested fast and offline against a fake
embedder -- see test_indexer.py -- instead of every test run needing a
real model and a live inference pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pathspec

from binsg.format import BsgFile, FileBlock, LineEntry, quantize, write_bsg_file
from binsg.hashing import content_hash
from binsg.embed import TextEmbedder


@dataclass
class IndexStats:
    files_total: int
    files_reused: int
    files_reembedded: int
    entries_total: int


@dataclass
class _PreviousFile:
    """Everything needed to reuse one file's previously-indexed lines
    without touching the embedder.
    """

    hash: int
    lines: list[LineEntry] = field(default_factory=list)


def _load_previous_index(output: Path) -> dict[str, _PreviousFile]:
    if not output.exists():
        return {}

    try:
        bsg = BsgFile(output)
    except (OSError, ValueError):
        # A previous index that fails to open (wrong format version,
        # corrupt file) is treated as "no previous index" rather than a
        # hard error -- a full re-embed is always a safe fallback.
        return {}

    try:
        result: dict[str, _PreviousFile] = {}
        matrix = bsg.matrix()
        for file_i in range(bsg.num_files):
            start, count = bsg.file_entry_range(file_i)
            lines: list[LineEntry] = []
            for entry_i in range(start, start + count):
                # .tolist() copies the row out of the mmap-backed numpy
                # view into plain Python ints, since this data needs to
                # outlive bsg.close() below.
                bits = [int(w) for w in matrix[entry_i].tolist()]
                lines.append(
                    LineEntry(line_number=bsg.entry_line(entry_i), text=bsg.entry_text(entry_i), bits=bits)
                )
            result[bsg.file_path(file_i)] = _PreviousFile(hash=bsg.file_hash(file_i), lines=lines)
        # Python doesn't drop a local variable just because a `try` block
        # ends -- `matrix` stays bound (and so keeps the mmap's buffer
        # export open) until the enclosing function returns, which is
        # after `finally` below would already have tried and failed to
        # close it. Deleting it explicitly here is what lets close()
        # succeed.
        del matrix
        return result
    finally:
        bsg.close()


def _gitignore_spec(lines: list[str]) -> pathspec.PathSpec:
    # "gitignore" is the current, non-deprecated pattern-factory name in
    # recent pathspec releases; "gitwildmatch" is the same matcher under
    # its older name, kept as a fallback for older pathspec versions
    # that don't recognize "gitignore" yet (from_lines raises KeyError
    # for an unregistered pattern factory name).
    try:
        return pathspec.PathSpec.from_lines("gitignore", lines)
    except KeyError:
        return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def _load_gitignore(directory: Path) -> pathspec.PathSpec | None:
    gitignore = directory / ".gitignore"
    if not gitignore.is_file():
        return None
    try:
        lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return _gitignore_spec(lines)


def _is_ignored(path: Path, specs: list[tuple[Path, pathspec.PathSpec]], is_dir: bool) -> bool:
    for base, spec in specs:
        rel = path.relative_to(base).as_posix()
        if is_dir:
            rel += "/"
        if spec.match_file(rel):
            return True
    return False


def collect_candidate_files(root: Path) -> list[Path]:
    """Lists candidate text files under root. If root is a single file,
    that's the whole list (keeps "index one file" working). If it's a
    directory, walks it recursively, honoring nested .gitignore files
    the way git itself cascades them down a directory tree.

    This is a faithful-but-narrower port of the Rust version's use of
    the `ignore` crate: it handles nested .gitignore files with
    gitwildmatch syntax (via the pathspec package) and, like `ignore`'s
    default `WalkBuilder` settings, also skips hidden entries (dotfiles
    and dot-directories, including .gitignore itself and .git) even
    when nothing in a .gitignore says to. It does not implement global
    gitignore, per-user excludes, or standalone .ignore files the way
    the `ignore` crate additionally does.
    """
    if root.is_file():
        return [root]

    files: list[Path] = []

    def walk(directory: Path, specs: list[tuple[Path, pathspec.PathSpec]]) -> None:
        local_spec = _load_gitignore(directory)
        if local_spec is not None:
            specs = [*specs, (directory, local_spec)]

        try:
            entries = sorted(directory.iterdir())
        except OSError:
            return

        for entry in entries:
            if entry.name.startswith("."):
                continue  # hidden entries are skipped by default, matching `ignore`'s WalkBuilder
            is_dir = entry.is_dir()
            if _is_ignored(entry, specs, is_dir):
                continue
            if is_dir:
                walk(entry, specs)
            elif entry.is_file():
                files.append(entry)

    walk(root, [])
    return files


def _looks_like_text(data: bytes) -> bool:
    """A quick, cheap binary-file filter: real text files essentially
    never contain a NUL byte, and checking the first few KB avoids
    reading (or worse, embedding line-by-line) a multi-megabyte binary
    in full.
    """
    probe_len = min(len(data), 8192)
    return b"\x00" not in data[:probe_len]


def _rust_style_lines(text: str) -> list[str]:
    """Mirrors Rust's str::lines(): splits on '\\n', strips a trailing
    '\\r' from each line, and (unlike a plain split) does not yield a
    trailing empty line for a string that ends with a newline, and
    yields no lines at all for an empty string. Deliberately narrower
    than str.splitlines(), which additionally splits on '\\r' alone,
    '\\v', '\\f', and several Unicode line separators Rust's .lines()
    does not treat as line boundaries -- using splitlines() here would
    shift line numbers relative to a .bsg file the Rust CLI produced
    from the same input.
    """
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def build_index(
    root: Path, output: Path, make_embedder: Callable[[], TextEmbedder]
) -> IndexStats:
    """Builds (or incrementally rebuilds) the .bsg index at `output` from
    the text files found under `root`. `make_embedder` is only ever
    called if at least one file actually needs (re-)embedding -- if
    every file's content hash matches the previous index, this function
    never constructs an embedder at all, which is what makes a no-op
    re-index require no model load and no network access.
    """
    candidates = collect_candidate_files(root)
    if not candidates:
        raise ValueError(f"no files found under {root}")

    previous = _load_previous_index(output)

    embedder: TextEmbedder | None = None
    dim_bits: int | None = None

    blocks: list[FileBlock] = []
    files_reused = 0
    files_reembedded = 0

    for path in candidates:
        try:
            data = path.read_bytes()
        except OSError:
            continue  # unreadable (permissions, dangling symlink, ...): skip, don't fail the run
        if not _looks_like_text(data):
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue  # not valid UTF-8: treat as binary, skip

        path_str = str(path)
        file_hash = content_hash(text.encode("utf-8"))

        prev = previous.get(path_str)
        if prev is not None and prev.hash == file_hash:
            files_reused += 1
            if dim_bits is None and prev.lines:
                dim_bits = len(prev.lines[0].bits) * 64
            blocks.append(
                FileBlock(
                    path=path_str,
                    hash=file_hash,
                    lines=[LineEntry(l.line_number, l.text, list(l.bits)) for l in prev.lines],
                )
            )
            continue

        # New or changed file: needs embedding. Construct the embedder
        # lazily, on the first file that actually needs it.
        if embedder is None:
            embedder = make_embedder()
        if dim_bits is None:
            dim_bits = embedder.dim()

        lines: list[LineEntry] = []
        for i, line_text in enumerate(_rust_style_lines(text)):
            if not line_text.strip():
                continue
            vector = embedder.embed(line_text)
            lines.append(LineEntry(line_number=i + 1, text=line_text, bits=quantize(vector)))
        files_reembedded += 1
        blocks.append(FileBlock(path=path_str, hash=file_hash, lines=lines))

    if dim_bits is None:
        raise ValueError("no files could be read or embedded")

    entries_total = sum(len(b.lines) for b in blocks)
    write_bsg_file(output, dim_bits, blocks)

    return IndexStats(
        files_total=len(blocks),
        files_reused=files_reused,
        files_reembedded=files_reembedded,
        entries_total=entries_total,
    )
