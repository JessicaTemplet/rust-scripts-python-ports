"""A bump-allocation arena -- conceptual port of a Rust arena built on
std::alloc.

Read this module's docstring before the code below; the honest answer to
"how do you port a bump allocator to Python" is that you can't, not
literally, and it's worth being upfront about why.

The Rust original grabbed one large raw block of memory with
`std::alloc::alloc` and handed out typed pointers into it by moving a
bump pointer forward -- no per-value call into the system allocator, no
locking, and (since bump-allocated bytes bypass Rust's normal drop glue)
manually registered destructors run by hand on reset/drop. That's sound
in Rust because the borrow checker enforces, at compile time, that no
reference into the arena outlives the arena itself.

None of the load-bearing parts of that technique exist in Python:

- There's no way to carve a "typed pointer" out of a raw byte buffer and
  have Python's object system treat it as a first-class object. Every
  Python object (an int, a string, an instance of a class) is already a
  heap allocation that CPython's own allocator owns; you cannot make one
  live inside a byte buffer you control without leaving the world of
  normal, safe Python (this is roughly what `ctypes` and `struct` are
  for, and even then only for C-layout-compatible data, not arbitrary
  Python objects).
- CPython already reference-counts and garbage-collects everything, so
  "bump-allocate to avoid the allocator" isn't a win the way it is in
  Rust -- Python's allocator is already in the loop for every object
  regardless of what this module does.
- There's no borrow checker, so there's no compile-time proof that a
  value handed out by `alloc` can't outlive a `reset()`. This port
  accepts that as a real, permanent gap: `reset()` here is a runtime
  contract ("don't keep using values after calling this"), not a
  compile-time guarantee.

What this port keeps is the *shape* of the API and the mental model:
values are grouped into growable "chunks" sized like the original
(`DEFAULT_CHUNK_SIZE` accounting, approximated via `sys.getsizeof`
rather than exact `Layout` math, since Python objects don't have a
fixed, inspectable memory layout the way `T: Sized` Rust values do), and
`reset()` runs any registered cleanup callbacks and then lets the chunk
be reused for new allocations rather than freed -- the same "free
everything at once" tradeoff the Rust version makes. `alloc()` returns
an `ArenaBox[T]` handle with a mutable `.value`, standing in for the
`&mut T` reference the Rust version hands back.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

DEFAULT_CHUNK_SIZE = 4096

T = TypeVar("T")


@dataclass
class ArenaBox(Generic[T]):
    """A handle to a value stored in the arena, standing in for the `&mut
    T` reference `Arena::alloc` returns in Rust. `.value` is mutable, so
    callers can update the stored value in place the way they would
    through a Rust `&mut T`.
    """

    value: T


class _Chunk:
    """A logical grouping of allocations, mirroring one raw memory block
    in the Rust version. There is no real shared byte buffer here -- each
    "chunk" is just a Python list of ArenaBox handles -- but capacity is
    still tracked in bytes (via `sys.getsizeof`) so growth happens on the
    same schedule the original arena used.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.used = 0
        self.boxes: list[ArenaBox] = []

    def try_alloc(self, box: ArenaBox, size: int) -> bool:
        if self.used + size > self.capacity:
            return False
        self.boxes.append(box)
        self.used += size
        return True

    def reset(self) -> None:
        self.boxes.clear()
        self.used = 0


class Arena:
    """A growable bump-allocation arena.

    Use it as a context manager (`with Arena() as arena:`) so cleanup
    callbacks registered via `alloc(..., on_drop=...)` are guaranteed to
    run when the `with` block exits -- Python has no equivalent to
    Rust's scope-based `Drop`, so this is the closest idiomatic
    substitute for "runs when the arena goes out of scope." Calling
    `close()` (or `reset()`) directly works too.
    """

    def __init__(self) -> None:
        self._chunks: list[_Chunk] = []
        self._drops: list[tuple[ArenaBox, Callable[[object], None]]] = []
        self._closed = False

    def alloc(self, value: T, on_drop: Callable[[T], None] | None = None) -> ArenaBox[T]:
        """Stores `value` in the arena and returns a mutable handle to it.

        `on_drop`, if given, is called with the value when the arena is
        reset or closed -- the closest equivalent to the Rust version's
        automatically-registered destructor, since Python has no compile
        time way to know a value "needs drop" the way `std::mem::needs_drop`
        does.
        """
        if self._closed:
            raise RuntimeError("cannot allocate from a closed Arena")

        box = ArenaBox(value)
        size = max(sys.getsizeof(value), 1)

        if not self._chunks or not self._chunks[-1].try_alloc(box, size):
            chunk_size = max(DEFAULT_CHUNK_SIZE, size * 2)
            chunk = _Chunk(chunk_size)
            if not chunk.try_alloc(box, size):
                # A single value bigger than a freshly sized chunk: give
                # it a chunk exactly its own size, same fallback the
                # Rust version's `saturating_mul(2)` sizing implies.
                chunk = _Chunk(size)
                chunk.try_alloc(box, size)
            self._chunks.append(chunk)

        if on_drop is not None:
            self._drops.append((box, on_drop))

        return box

    def chunk_count(self) -> int:
        return len(self._chunks)

    def reset(self) -> None:
        """Runs every registered cleanup callback and rewinds all chunks
        back to empty, so the arena's bookkeeping can be reused for new
        allocations. Unlike Rust, nothing here forces old ArenaBox handles
        to stop being usable -- that's on the caller, same as any other
        runtime-checked (rather than compile-time-checked) contract.
        """
        self._run_drops()
        for chunk in self._chunks:
            chunk.reset()

    def close(self) -> None:
        self._run_drops()
        self._chunks.clear()
        self._closed = True

    def _run_drops(self) -> None:
        # Reverse order mirrors the order a stack of local variables
        # would unwind in, matching the Rust version.
        for box, callback in reversed(self._drops):
            callback(box.value)
        self._drops.clear()

    def __enter__(self) -> "Arena":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
