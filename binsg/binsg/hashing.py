"""A content hash used purely for local change-detection between index
runs -- "does this file's content match what's already indexed" -- not a
security or integrity guarantee.
"""

from __future__ import annotations

import hashlib


def content_hash(data: bytes) -> int:
    """Returns a 64-bit hash of `data`, stable across separate process runs.

    Rust's std::collections::hash_map::DefaultHasher (SipHash) is seeded
    with a fixed all-zero key by default, so it produces the same output
    for the same bytes across separate runs of the same program -- which
    is exactly what's needed here, since a re-index run compares a
    freshly computed hash against one stored in a *previous* run's .bsg
    file.

    Python's built-in `hash()` cannot be used for this: for str and
    bytes it is deliberately randomized per process (PYTHONHASHSEED) as
    a security hardening measure against hash-flooding attacks, so the
    same content would hash differently between two `python`
    invocations, silently breaking every incremental re-index. hashlib's
    algorithms are unaffected by hash randomization, so blake2b (fast,
    stdlib, supports an 8-byte digest directly) gives the same
    "deterministic across runs" property Rust's DefaultHasher relies on
    here.
    """
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "little")
