"""Tests for binsg.format, mirroring the Rust test suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from binsg.format import BsgFile, FileBlock, LineEntry, hamming_distance, quantize, write_bsg_file


def _line(n: int, text: str, vector: list[float]) -> LineEntry:
    return LineEntry(line_number=n, text=text, bits=quantize(vector))


class QuantizeTests(unittest.TestCase):
    def test_quantize_maps_sign_to_bits(self) -> None:
        bits = quantize([1.0, -1.0, 0.0, 2.5, -0.001])
        self.assertEqual(len(bits), 1)
        self.assertEqual(bits[0], (1 << 0) | (1 << 3))

    def test_identical_vectors_have_zero_hamming_distance(self) -> None:
        bits = quantize([1.0, -1.0, 1.0, 1.0, -1.0])
        self.assertEqual(hamming_distance(bits, bits), 0)


class RoundTripTests(unittest.TestCase):
    def test_round_trips_through_a_real_file_with_multiple_source_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bsg"

            files = [
                FileBlock(
                    path="notes/a.txt",
                    hash=111,
                    lines=[
                        _line(1, "first line of a", [1.0, -1.0, 1.0]),
                        _line(2, "second line of a", [-1.0, -1.0, 1.0]),
                    ],
                ),
                FileBlock(
                    path="notes/b.txt",
                    hash=222,
                    lines=[_line(1, "only line of b", [1.0, 1.0, -1.0])],
                ),
            ]

            write_bsg_file(path, 3, files)
            bsg = BsgFile(path)
            try:
                self.assertEqual(bsg.dim_bits, 3)
                self.assertEqual(bsg.num_entries, 3)
                self.assertEqual(bsg.num_files, 2)

                self.assertEqual(bsg.file_path(0), "notes/a.txt")
                self.assertEqual(bsg.file_hash(0), 111)
                self.assertEqual(bsg.file_entry_range(0), (0, 2))

                self.assertEqual(bsg.file_path(1), "notes/b.txt")
                self.assertEqual(bsg.file_hash(1), 222)
                self.assertEqual(bsg.file_entry_range(1), (2, 1))

                self.assertEqual(bsg.entry_file_index(0), 0)
                self.assertEqual(bsg.entry_line(0), 1)
                self.assertEqual(bsg.entry_text(0), "first line of a")

                self.assertEqual(bsg.entry_file_index(2), 1)
                self.assertEqual(bsg.entry_line(2), 1)
                self.assertEqual(bsg.entry_text(2), "only line of b")

                matrix = bsg.matrix()
                self.assertEqual(matrix.shape, (3, 1))
                self.assertEqual(int(matrix[0, 0]), files[0].lines[0].bits[0])
                self.assertEqual(int(matrix[2, 0]), files[1].lines[0].bits[0])
                del matrix  # see BsgFile.close()'s docstring note on buffer exports
            finally:
                bsg.close()

    def test_rejects_files_with_a_bad_magic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bsg"
            path.write_bytes(b"NOPE-this-is-not-a-bsg-file-at-all")

            with self.assertRaises(ValueError) as ctx:
                BsgFile(path)
            self.assertIn("bad magic", str(ctx.exception))

    def test_rejects_a_mismatched_word_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bsg"
            bad_line = LineEntry(line_number=1, text="x", bits=[1, 2])  # 2 words for a 3-bit index
            with self.assertRaises(ValueError):
                write_bsg_file(path, 3, [FileBlock(path="a.txt", hash=1, lines=[bad_line])])


if __name__ == "__main__":
    unittest.main()
