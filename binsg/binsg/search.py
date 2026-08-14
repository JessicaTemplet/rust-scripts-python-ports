"""The actual search: a vectorized scan over every packed row in a
memory-mapped bit matrix, ranked by Hamming distance to a query.

The Rust version parallelizes this scan across CPU cores with rayon,
since each comparison (XOR + popcount) is cheap enough that the scan is
dominated by memory bandwidth, not compute -- exactly the shape of
workload that benefits from spreading across cores. Plain Python threads
can't do that (the GIL serializes pure-Python bytecode), so this port
takes the other fast path available: numpy vectorizes the XOR and
popcount across the *entire* matrix in one operation, in C, with no
per-row Python interpreter overhead at all. For the matrix sizes this
format is built for, that comfortably beats a hand-rolled multi-threaded
Python loop, and needs no thread pool or process pool to do it.
"""

from __future__ import annotations

import numpy as np

from binsg.format import BsgFile

# Precomputed once: the popcount of every possible byte value, used as a
# fallback on numpy versions that predate np.bitwise_count (added in
# numpy 2.0).
_POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


def _popcount_rows(xor: np.ndarray) -> np.ndarray:
    """Sums the popcount of every uint64 word in each row, returning one
    value per row.
    """
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(xor).sum(axis=1, dtype=np.uint32)

    byte_view = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1] * 8)
    return _POPCOUNT_TABLE[byte_view].sum(axis=1, dtype=np.uint32)


def search_top_k(bsg: BsgFile, query_bits: list[int], top_k: int) -> list[tuple[int, int]]:
    """Returns up to top_k (entry_index, hamming_distance) pairs, sorted
    by ascending distance (closest match first).
    """
    matrix = bsg.matrix()
    if matrix.shape[0] == 0 or top_k <= 0:
        return []

    query = np.array(query_bits, dtype="<u8")
    xor = matrix ^ query  # broadcasts the query across every row
    distances = _popcount_rows(xor)

    k = min(top_k, distances.shape[0])
    # argpartition + a small sort of just the top k avoids a full O(n log n)
    # sort of the whole matrix when top_k is much smaller than num_entries,
    # while still producing an exact top-k in ascending-distance order.
    if k < distances.shape[0]:
        candidate_idx = np.argpartition(distances, k - 1)[:k]
    else:
        candidate_idx = np.arange(distances.shape[0])
    ordered = candidate_idx[np.argsort(distances[candidate_idx], kind="stable")]

    return [(int(i), int(distances[i])) for i in ordered]
