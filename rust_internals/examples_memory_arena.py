"""Demonstrates the arena allocating a singly linked list.

In the Rust original this is the point of the example: a pointer-heavy
structure that would normally need Rc<RefCell<..>> gets built out of
plain borrowed references instead, because everything lives in the
arena. In Python, every object is already reference-counted and
garbage-collected, so a linked list needs no special allocator at all --
this example exists purely to mirror the Rust demo's shape, not because
Python needs the arena to build one.
"""

from __future__ import annotations

from dataclasses import dataclass

from memory_arena import Arena, ArenaBox


@dataclass
class Node:
    value: int
    next: "ArenaBox[Node] | None"


def main() -> None:
    with Arena() as arena:
        head: ArenaBox[Node] | None = None
        for value in range(5, 0, -1):
            head = arena.alloc(Node(value=value, next=head))

        print("list:", end="")
        cursor = head
        while cursor is not None:
            print(f" {cursor.value.value}", end="")
            cursor = cursor.value.next
        print()

        print(f"chunks used: {arena.chunk_count()}")


if __name__ == "__main__":
    main()
