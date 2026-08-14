"""Command-line argument parsing, mirroring the original clap-derived Cli struct."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field


@dataclass
class Cli:
    pattern: str
    paths: list[str]
    ignore_case: bool = False
    fixed_strings: bool = False
    word_regexp: bool = False
    count: bool = False
    no_line_number: bool = False
    before_context: int = 0
    after_context: int = 0
    context: int | None = None
    file_type: list[str] = field(default_factory=list)
    hidden: bool = False
    binary: bool = False
    no_color: bool = False
    threads: int | None = None
    stats: bool = False

    def context_lines(self) -> tuple[int, int]:
        """Resolves -A/-B/-C into a single (before, after) pair."""
        if self.context is not None:
            return (self.context, self.context)
        return (self.before_context, self.after_context)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tgrep",
        description="turbogrep: a multi-threaded, memory-mapped text search tool.",
    )
    parser.add_argument(
        "pattern",
        help="Pattern to search for. A regular expression unless --fixed-strings is set.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["."],
        help="Files or directories to search. Defaults to the current directory.",
    )
    parser.add_argument("-i", "--ignore-case", action="store_true", help="Case insensitive search.")
    parser.add_argument(
        "-F",
        "--fixed-strings",
        action="store_true",
        help="Treat the pattern as a literal string instead of a regular expression.",
    )
    parser.add_argument("-w", "--word-regexp", action="store_true", help="Only match whole words.")
    parser.add_argument(
        "-c",
        "--count",
        action="store_true",
        help="Print only a per-file count of matching lines, not the lines themselves.",
    )
    parser.add_argument(
        "-N", "--no-line-number", action="store_true", help="Suppress line numbers in the output."
    )
    parser.add_argument(
        "-B",
        "--before-context",
        type=int,
        default=0,
        help="Number of lines of context to show before each match.",
    )
    parser.add_argument(
        "-A",
        "--after-context",
        type=int,
        default=0,
        help="Number of lines of context to show after each match.",
    )
    parser.add_argument(
        "-C",
        "--context",
        type=int,
        default=None,
        help="Number of lines of context on both sides of a match. Overrides -A/-B.",
    )
    parser.add_argument(
        "-t",
        "--type",
        dest="file_type",
        action="append",
        default=[],
        metavar="EXT",
        help="Restrict the search to files with this extension (repeatable), e.g. -t rs -t toml",
    )
    parser.add_argument(
        "--hidden",
        action="store_true",
        help=(
            "Include hidden files and directories, and skip the default ignore list "
            "(.git, target, node_modules, .venv, __pycache__)."
        ),
    )
    parser.add_argument("--binary", action="store_true", help="Also search files that look like binaries.")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output.")
    parser.add_argument(
        "-j",
        "--threads",
        type=int,
        default=None,
        help="Number of worker threads. Defaults to the number of logical CPUs.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print a summary line (files searched, files matched, elapsed time).",
    )
    parser.add_argument("--version", action="version", version="tgrep 0.1.0")
    return parser


def parse_args(argv: list[str] | None = None) -> Cli:
    parser = build_parser()
    ns = parser.parse_args(argv)
    return Cli(
        pattern=ns.pattern,
        paths=ns.paths,
        ignore_case=ns.ignore_case,
        fixed_strings=ns.fixed_strings,
        word_regexp=ns.word_regexp,
        count=ns.count,
        no_line_number=ns.no_line_number,
        before_context=ns.before_context,
        after_context=ns.after_context,
        context=ns.context,
        file_type=ns.file_type,
        hidden=ns.hidden,
        binary=ns.binary,
        no_color=ns.no_color,
        threads=ns.threads,
        stats=ns.stats,
    )


def default_thread_count() -> int:
    return os.cpu_count() or 1
