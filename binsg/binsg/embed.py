"""The one interface binsg's engine needs from an embedding backend.

Nothing in `binsg.format`, `binsg.indexer`, or `binsg.search` depends on
sentence-transformers, an HTTP client, or any specific model -- that's
deliberate, mirroring the Rust workspace's binsg-core/binsg-candle split.
Anyone who wants binary-quantized, mmap-backed similarity search over
their own embeddings can implement this Protocol against a local model,
a remote API call, or anything else that produces a fixed-size float
vector per string. `binsg.sentence_embedder.Embedder` is one
implementation, not the only one that could exist.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TextEmbedder(Protocol):
    def dim(self) -> int:
        """The dimensionality of vectors this embedder produces. Must
        match the dim_bits an index was built with for search to be
        meaningful; binsg.format.BsgFile and the CLI both check this
        before running a query.
        """
        ...

    def embed(self, text: str) -> list[float]:
        """Embeds one piece of text into a fixed-size float vector."""
        ...
