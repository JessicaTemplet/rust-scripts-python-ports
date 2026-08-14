"""binsg: a tiny local semantic grep.

Binary-quantized embedding search over text files or whole directories.
Ported from a three-crate Rust workspace (binsg-core, binsg-candle,
binsg-cli); this package keeps the same split as modules instead of
crates:

- `binsg.format` / `binsg.hashing` / `binsg.indexer` / `binsg.search` --
  the reusable engine (the .bsg file format, quantization, the
  incremental directory indexer, and the parallel Hamming-distance
  search). No dependency on any specific embedding backend -- it works
  against anything implementing the `TextEmbedder` protocol.
- `binsg.sentence_embedder` -- a `TextEmbedder` implementation backed by
  a local sentence-transformers model, standing in for the Rust
  version's hand-built candle/BERT pipeline. See that module's docstring
  for why wrapping sentence-transformers is the idiomatic Python
  equivalent rather than reimplementing a BERT forward pass by hand.
- `binsg.cli` -- the command-line tool, gluing the two together.
"""

from binsg.embed import TextEmbedder
from binsg.format import BsgFile, FileBlock, LineEntry, hamming_distance, quantize
from binsg.hashing import content_hash
from binsg.indexer import IndexStats, build_index
from binsg.search import search_top_k

__all__ = [
    "TextEmbedder",
    "BsgFile",
    "FileBlock",
    "LineEntry",
    "hamming_distance",
    "quantize",
    "content_hash",
    "IndexStats",
    "build_index",
    "search_top_k",
]
