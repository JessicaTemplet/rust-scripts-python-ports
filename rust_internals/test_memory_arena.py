"""Tests for the memory_arena port, adapted from the Rust test suite.

Some Rust tests don't have a meaningful Python analogue and are
intentionally left out -- see the notes on each below. Run with:
    python -m unittest test_memory_arena -v
"""

from __future__ import annotations

import unittest

from memory_arena import Arena, DEFAULT_CHUNK_SIZE


class MemoryArenaTests(unittest.TestCase):
    def test_stores_and_returns_correct_values(self) -> None:
        with Arena() as arena:
            a = arena.alloc(41)
            b = arena.alloc("hello")
            c = arena.alloc([1, 2, 3])

            self.assertEqual(a.value, 41)
            self.assertEqual(b.value, "hello")
            self.assertEqual(c.value, [1, 2, 3])

    # The Rust test `respects_type_alignment` has no Python analogue:
    # CPython objects don't have caller-controlled memory alignment the
    # way a `#[repr(align(64))]` Rust struct does, since Python objects
    # are never embedded directly into a byte buffer the way the Rust
    # arena embeds them into its raw chunks.

    def test_allocates_many_values_across_chunk_growth(self) -> None:
        with Arena() as arena:
            boxes = [arena.alloc(i) for i in range(2000)]

            for i, box in enumerate(boxes):
                self.assertEqual(box.value, i)

            self.assertGreater(
                arena.chunk_count(), 1, f"expected chunk growth, got {arena.chunk_count()} chunk(s)"
            )

    def test_drop_glue_runs_when_arena_closes(self) -> None:
        counter = {"n": 0}

        def on_drop(_value: object) -> None:
            counter["n"] += 1

        with Arena() as arena:
            for i in range(5):
                arena.alloc(i, on_drop=on_drop)
            self.assertEqual(counter["n"], 0, "destructors shouldn't run before the arena closes")

        self.assertEqual(counter["n"], 5)

    def test_reset_runs_drops_and_allows_reuse(self) -> None:
        counter = {"n": 0}

        def on_drop(_value: object) -> None:
            counter["n"] += 1

        arena = Arena()
        for i in range(3):
            arena.alloc(i, on_drop=on_drop)
        arena.reset()
        self.assertEqual(counter["n"], 3)

        # The chunk bookkeeping should still be usable after a reset.
        box = arena.alloc(99)
        self.assertEqual(box.value, 99)

        for i in range(2):
            arena.alloc(i, on_drop=on_drop)
        arena.close()
        self.assertEqual(counter["n"], 5)

    def test_alloc_after_close_raises(self) -> None:
        arena = Arena()
        arena.alloc(1)
        arena.close()
        with self.assertRaises(RuntimeError):
            arena.alloc(2)

    def test_default_chunk_size_matches_original(self) -> None:
        self.assertEqual(DEFAULT_CHUNK_SIZE, 4096)


if __name__ == "__main__":
    unittest.main()
