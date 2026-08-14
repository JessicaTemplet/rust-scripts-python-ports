"""Tests for binsg.hashing, mirroring the Rust test suite.

Run with: python -m unittest test_hashing test_format test_search test_indexer -v
"""

from __future__ import annotations

import subprocess
import sys
import unittest

from binsg.hashing import content_hash


class ContentHashTests(unittest.TestCase):
    def test_same_content_hashes_the_same(self) -> None:
        self.assertEqual(content_hash(b"hello world"), content_hash(b"hello world"))

    def test_different_content_hashes_differently(self) -> None:
        self.assertNotEqual(content_hash(b"hello world"), content_hash(b"hello there"))

    def test_empty_content_is_a_valid_input(self) -> None:
        content_hash(b"")  # just needs to not raise

    def test_stable_across_separate_processes(self) -> None:
        # This is the property Rust's DefaultHasher gives for free and
        # Python's built-in hash() explicitly does not: the same bytes
        # must hash identically in two separate interpreter invocations,
        # since that's exactly what comparing a fresh hash against one
        # stored in a previous run's .bsg file relies on.
        script = "from binsg.hashing import content_hash; print(content_hash(b'stable across runs'))"
        first = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        second = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertEqual(first.stdout, second.stdout)


if __name__ == "__main__":
    unittest.main()
