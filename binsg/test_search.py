"""Tests for binsg.search, mirroring the Rust test suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from binsg.format import BsgFile, FileBlock, LineEntry, quantize, write_bsg_file
from binsg.search import search_top_k


class SearchTopKTests(unittest.TestCase):
    def test_ranks_closest_matches_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bsg"

            files = [
                FileBlock(
                    path="a.txt",
                    hash=1,
                    lines=[
                        LineEntry(1, "exact match", quantize([1.0, 1.0, 1.0])),
                        LineEntry(2, "opposite", quantize([-1.0, -1.0, -1.0])),
                        LineEntry(3, "close", quantize([1.0, 1.0, -1.0])),
                    ],
                )
            ]
            write_bsg_file(path, 3, files)

            bsg = BsgFile(path)
            try:
                query = quantize([1.0, 1.0, 1.0])
                ranked = search_top_k(bsg, query, 2)

                self.assertEqual(len(ranked), 2)
                self.assertEqual(ranked[0], (0, 0))  # exact match first, distance 0
                self.assertEqual(ranked[1][0], 2)  # "close" is the next-nearest
            finally:
                bsg.close()

    def test_top_k_larger_than_available_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bsg"
            files = [
                FileBlock(
                    path="a.txt",
                    hash=1,
                    lines=[LineEntry(1, "only line", quantize([1.0, -1.0]))],
                )
            ]
            write_bsg_file(path, 2, files)

            bsg = BsgFile(path)
            try:
                ranked = search_top_k(bsg, quantize([1.0, -1.0]), 50)
                self.assertEqual(ranked, [(0, 0)])
            finally:
                bsg.close()


if __name__ == "__main__":
    unittest.main()
