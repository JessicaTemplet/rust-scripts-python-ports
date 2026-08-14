"""Tests for the turbogrep port.

Run with: python -m unittest test_turbogrep -v
"""

from __future__ import annotations

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

from turbogrep import walker
from turbogrep.cli import Cli
from turbogrep.main import build_pattern, run
from turbogrep.searcher import search_file


class WalkerTests(unittest.TestCase):
    def test_skips_default_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "main.py").write_text("print('hi')\n")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("ignored\n")
            (root / "target").mkdir()
            (root / "target" / "build.log").write_text("ignored\n")

            files = walker.collect_files([str(root)], include_hidden=False, extensions=[])
            names = {f.name for f in files}

            self.assertIn("main.py", names)
            self.assertNotIn("config", names)
            self.assertNotIn("build.log", names)

    def test_extension_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n")
            (root / "b.toml").write_text("x = 1\n")

            files = walker.collect_files([str(root)], include_hidden=False, extensions=["py"])
            names = {f.name for f in files}

            self.assertEqual(names, {"a.py"})

    def test_single_file_always_included(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hidden = root / ".hidden.py"
            hidden.write_text("x = 1\n")

            files = walker.collect_files([str(hidden)], include_hidden=False, extensions=[])

            self.assertEqual(files, [hidden])


class SearcherTests(unittest.TestCase):
    def test_finds_matches_with_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text("one\ntwo\nmatch here\nfour\nfive\n")

            pattern = re.compile(b"match")
            result = search_file(path, pattern, before=1, after=1, allow_binary=False)

            assert result is not None
            self.assertEqual(result.match_count, 1)
            numbers = [line.line_number for line in result.lines]
            self.assertEqual(numbers, [2, 3, 4])
            self.assertTrue(result.lines[0].is_context)
            self.assertFalse(result.lines[1].is_context)
            self.assertTrue(result.lines[2].is_context)

    def test_empty_file_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.txt"
            path.write_text("")

            result = search_file(path, re.compile(b"x"), 0, 0, False)
            self.assertIsNone(result)

    def test_binary_file_skipped_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bin.dat"
            path.write_bytes(b"\x00\x01\x02match\x00")

            skipped = search_file(path, re.compile(b"match"), 0, 0, allow_binary=False)
            self.assertIsNone(skipped)

            included = search_file(path, re.compile(b"match"), 0, 0, allow_binary=True)
            assert included is not None
            self.assertEqual(included.match_count, 1)

    def test_multibyte_utf8_highlight_alignment(self) -> None:
        # "café match" -- the accented e is 2 bytes in UTF-8, so a naive
        # str-index-based highlight would misplace the highlight for
        # anything after it. Byte-offset match_ranges plus byte-based
        # highlighting (see output._highlight) must still land correctly.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unicode.txt"
            path.write_text("café match\n", encoding="utf-8")

            result = search_file(path, re.compile(b"match"), 0, 0, False)
            assert result is not None
            line = result.lines[0]
            start, end = line.match_ranges[0]
            self.assertEqual(line.raw[start:end], b"match")


class BuildPatternTests(unittest.TestCase):
    def test_fixed_strings_escapes_regex_metacharacters(self) -> None:
        cli = Cli(pattern="a.b(c)", paths=["."], fixed_strings=True)
        pattern = build_pattern(cli)
        self.assertIsNotNone(pattern.search(b"xxa.b(c)xx"))
        self.assertIsNone(pattern.search(b"xxaXb(c)xx"))

    def test_word_regexp_wraps_boundaries(self) -> None:
        cli = Cli(pattern="cat", paths=["."], word_regexp=True)
        pattern = build_pattern(cli)
        self.assertIsNotNone(pattern.search(b"a cat sat"))
        self.assertIsNone(pattern.search(b"category"))


class EndToEndTests(unittest.TestCase):
    def test_run_finds_match_and_reports_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.txt"
            path.write_text("hello world\ngoodbye\n")

            cli = Cli(pattern="hello", paths=[str(path)], threads=1, no_color=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                found = run(cli)

            self.assertTrue(found)
            self.assertIn("hello world", buf.getvalue())

    def test_run_no_match_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.txt"
            path.write_text("nothing interesting\n")

            cli = Cli(pattern="zzz-not-present", paths=[str(path)], threads=1, no_color=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                found = run(cli)

            self.assertFalse(found)


if __name__ == "__main__":
    unittest.main()
