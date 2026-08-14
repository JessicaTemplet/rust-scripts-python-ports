"""Tests for binsg.indexer's incremental reuse-vs-reembed decisions,
mirroring the Rust test suite. Uses a fake, deterministic, network-free
embedder so this runs in milliseconds -- no real model, no download.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from binsg.format import BsgFile
from binsg.hashing import content_hash
from binsg.indexer import build_index


class FakeEmbedder:
    """A fast, deterministic stand-in for a real embedder: turns text
    into a reproducible pseudo-vector via a content hash. Not
    semantically meaningful, but exactly as good as the real thing for
    testing whether the incremental logic decided to call the embedder
    or not.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim
        self.calls = 0

    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        h = content_hash(text.encode("utf-8"))
        return [1.0 if (h >> (i % 64)) & 1 else -1.0 for i in range(self._dim)]


class IndexerTests(unittest.TestCase):
    def test_indexes_all_files_on_first_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.txt").write_text("hello world\nsecond line\n")
            (d / "b.txt").write_text("another file\n")
            output = d / "out.bsg"

            embedder = FakeEmbedder()
            stats = build_index(d, output, lambda: embedder)

            self.assertEqual(stats.files_total, 2)
            self.assertEqual(stats.files_reembedded, 2)
            self.assertEqual(stats.files_reused, 0)
            self.assertEqual(stats.entries_total, 3)  # 2 lines + 1 line
            self.assertEqual(embedder.calls, 3)

    def test_unchanged_files_are_reused_without_calling_the_embedder_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.txt").write_text("hello world\n")
            (d / "b.txt").write_text("another file\n")
            output = d / "out.bsg"

            first_embedder = FakeEmbedder()
            build_index(d, output, lambda: first_embedder)
            self.assertEqual(first_embedder.calls, 2)

            embedder_constructed = {"flag": False}

            def make_embedder() -> FakeEmbedder:
                embedder_constructed["flag"] = True
                return FakeEmbedder()

            stats = build_index(d, output, make_embedder)

            self.assertEqual(stats.files_reused, 2)
            self.assertEqual(stats.files_reembedded, 0)
            self.assertFalse(
                embedder_constructed["flag"],
                "the embedder should never even be constructed when nothing changed",
            )

    def test_only_the_changed_file_is_reembedded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.txt").write_text("hello world\n")
            (d / "b.txt").write_text("another file\n")
            output = d / "out.bsg"

            build_index(d, output, lambda: FakeEmbedder())

            (d / "b.txt").write_text("another file, but changed now\n")

            stats = build_index(d, output, lambda: FakeEmbedder())

            self.assertEqual(stats.files_reused, 1)
            self.assertEqual(stats.files_reembedded, 1)

            bsg = BsgFile(output)
            try:
                texts = {bsg.entry_text(i) for i in range(bsg.num_entries)}
            finally:
                bsg.close()
            self.assertIn("hello world", texts)
            self.assertIn("another file, but changed now", texts)
            self.assertNotIn("another file", texts)

    def test_deleted_files_drop_out_of_the_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.txt").write_text("hello world\n")
            (d / "b.txt").write_text("another file\n")
            output = d / "out.bsg"

            build_index(d, output, lambda: FakeEmbedder())
            (d / "b.txt").unlink()

            stats = build_index(d, output, lambda: FakeEmbedder())

            self.assertEqual(stats.files_total, 1)
            bsg = BsgFile(output)
            try:
                self.assertEqual(bsg.num_files, 1)
                self.assertEqual(bsg.file_path(0), str(d / "a.txt"))
            finally:
                bsg.close()

    def test_gitignored_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / ".gitignore").write_text("ignored.txt\n")
            (d / "kept.txt").write_text("keep this line\n")
            (d / "ignored.txt").write_text("should not appear\n")
            output = d / "out.bsg"

            stats = build_index(d, output, lambda: FakeEmbedder())

            self.assertEqual(stats.files_total, 1)
            bsg = BsgFile(output)
            try:
                self.assertEqual(bsg.file_path(0), str(d / "kept.txt"))
            finally:
                bsg.close()

    def test_binary_looking_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "text.txt").write_text("a normal line\n")
            (d / "data.bin").write_bytes(bytes([0, 1, 2, 3, 0, 0, 0]))
            output = d / "out.bsg"

            stats = build_index(d, output, lambda: FakeEmbedder())

            self.assertEqual(stats.files_total, 1)
            bsg = BsgFile(output)
            try:
                self.assertEqual(bsg.file_path(0), str(d / "text.txt"))
            finally:
                bsg.close()


if __name__ == "__main__":
    unittest.main()
