"""Entry point: argument parsing, pattern building, and the search pipeline.

Rust used rayon (a work-stealing thread pool) since Rust threads aren't
limited by anything like Python's GIL. CPython threads can't run regex
matching on multiple cores at once, so this port uses
concurrent.futures.ProcessPoolExecutor instead -- one OS process per
worker, each compiling the pattern once (via the pool initializer) and
then searching whatever files it's handed. Results stream back to the
main process and are printed as they arrive, which plays the same role
the Rust version's dedicated printer thread did: only one place ever
writes to stdout, so output from different files never interleaves.
"""

from __future__ import annotations

import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from turbogrep import walker
from turbogrep.cli import Cli, default_thread_count, parse_args
from turbogrep.errors import InvalidPatternError, SearchError
from turbogrep.output import ErrorMessage, Message, PrintOptions, ResultMessage, run_printer
from turbogrep.searcher import search_file

# Set once per worker process by _init_worker, then reused for every file
# that process searches.
_worker_pattern: re.Pattern[bytes]
_worker_before: int
_worker_after: int
_worker_allow_binary: bool


def build_pattern(cli: Cli) -> re.Pattern[bytes]:
    raw = re.escape(cli.pattern) if cli.fixed_strings else cli.pattern

    if cli.word_regexp:
        raw = rf"\b{raw}\b"

    flags = re.IGNORECASE if cli.ignore_case else 0
    try:
        return re.compile(raw.encode("utf-8"), flags)
    except re.error as source:
        raise InvalidPatternError(cli.pattern, source) from source


def _init_worker(pattern_source: bytes, flags: int, before: int, after: int, allow_binary: bool) -> None:
    global _worker_pattern, _worker_before, _worker_after, _worker_allow_binary
    _worker_pattern = re.compile(pattern_source, flags)
    _worker_before = before
    _worker_after = after
    _worker_allow_binary = allow_binary


def _search_one(path: Path) -> Message:
    try:
        result = search_file(path, _worker_pattern, _worker_before, _worker_after, _worker_allow_binary)
    except SearchError as err:
        return ErrorMessage(path=path, detail=str(err))
    if result is None:
        return ResultMessage(result=None)  # type: ignore[arg-type]  # sentinel, filtered below
    return ResultMessage(result=result)


def run(cli: Cli) -> bool:
    started = time.perf_counter()
    pattern = build_pattern(cli)
    before, after = cli.context_lines()
    use_color = not cli.no_color and sys.stdout.isatty()

    files = walker.collect_files(cli.paths, cli.hidden, cli.file_type)
    if not files:
        print("tgrep: no files found under the given path(s)", file=sys.stderr)
        return False

    threads = cli.threads or default_thread_count()
    print_opts = PrintOptions(
        count_only=cli.count,
        show_line_numbers=not cli.no_line_number,
        use_color=use_color,
    )

    files_searched = len(files)

    def messages():
        with ProcessPoolExecutor(
            max_workers=threads,
            initializer=_init_worker,
            initargs=(pattern.pattern, pattern.flags, before, after, cli.binary),
        ) as pool:
            for message in pool.map(_search_one, files):
                if isinstance(message, ResultMessage) and message.result is None:
                    continue  # empty or binary file, silently skipped
                yield message

    stats = run_printer(messages(), print_opts)

    if cli.stats:
        elapsed = time.perf_counter() - started
        print(
            f"\n{files_searched} files searched, {stats.files_matched} files matched, "
            f"{stats.total_matches} total matches, {stats.files_errored} errors, "
            f"{elapsed:.2f}s elapsed",
            file=sys.stderr,
        )

    return stats.total_matches > 0


def main(argv: list[str] | None = None) -> int:
    cli = parse_args(argv)
    try:
        found_match = run(cli)
    except InvalidPatternError as err:
        print(f"tgrep: {err}", file=sys.stderr)
        return 2
    except Exception as err:  # noqa: BLE001 - top-level catch-all, mirrors anyhow's role in main.rs
        print(f"tgrep: {err}", file=sys.stderr)
        return 2

    return 0 if found_match else 1


if __name__ == "__main__":
    sys.exit(main())
