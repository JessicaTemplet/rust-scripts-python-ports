"""binsg: a tiny local semantic grep -- the CLI.

All the actual logic (the .bsg file format, incremental directory
indexing, vectorized Hamming-distance search) lives in the sibling
modules, decoupled from any embedding backend. This module just wires
that up to binsg.sentence_embedder (a local sentence-transformers model)
and argparse.

Usage:
    python -m binsg.cli index ./notes --output notes.bsg
    python -m binsg.cli search "how do I reset my password" notes.bsg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from binsg import format as bsg_format
from binsg.indexer import build_index
from binsg.search import search_top_k


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="binsg", description="A tiny local semantic grep over binary-quantized embeddings"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_p = sub.add_parser(
        "index", help="Recursively embed a file or directory and write/update a .bsg index."
    )
    index_p.add_argument(
        "input",
        type=Path,
        help="A text file, or a directory to walk recursively (respecting .gitignore).",
    )
    index_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("out.bsg"),
        help="Where to write the .bsg file. If it already exists, this is an incremental update.",
    )
    index_p.add_argument(
        "--model-dir",
        type=Path,
        default=Path("model"),
        help="Directory holding (or to download) the sentence-transformers model.",
    )

    search_p = sub.add_parser("search", help="Search a .bsg file for lines closest to a query.")
    search_p.add_argument("query", help="The text to search for.")
    search_p.add_argument("file", type=Path, help="The .bsg file to search, built with `index`.")
    search_p.add_argument(
        "--model-dir",
        type=Path,
        default=Path("model"),
        help="Directory holding (or to download) the model. Must match the one used to build the index.",
    )
    search_p.add_argument("-k", "--top-k", type=int, default=10, help="Maximum number of results to print.")

    return parser


def _make_embedder(model_dir: Path):
    from binsg.sentence_embedder import Embedder

    return Embedder.load_or_fetch(model_dir)


def run_index(input_path: Path, output: Path, model_dir: Path) -> None:
    stats = build_index(input_path, output, lambda: _make_embedder(model_dir))
    print(
        f"{output}: {stats.files_total} files ({stats.files_reused} reused, "
        f"{stats.files_reembedded} embedded), {stats.entries_total} lines indexed"
    )


def run_search(query: str, file: Path, model_dir: Path, top_k: int) -> None:
    bsg = bsg_format.BsgFile(file)
    try:
        embedder = _make_embedder(model_dir)

        if bsg.dim_bits != embedder.dim():
            raise SystemExit(
                f"index was built with a {bsg.dim_bits}-bit model but the loaded model produces "
                f"{embedder.dim()} bits; use the same --model-dir for indexing and searching"
            )

        query_vector = embedder.embed(query)
        query_bits = bsg_format.quantize(query_vector)
        dim_bits = float(bsg.dim_bits)

        print(f"searching {bsg.num_entries} entries across {bsg.num_files} files...", file=sys.stderr)

        for i, distance in search_top_k(bsg, query_bits, top_k):
            similarity = 1.0 - (distance / dim_bits)
            path = bsg.file_path(bsg.entry_file_index(i))
            line = bsg.entry_line(i)
            print(f"{similarity:.4f}\t{path}:{line}:\t{bsg.entry_text(i)}")
    finally:
        bsg.close()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "index":
            run_index(args.input, args.output, args.model_dir)
        else:
            run_search(args.query, args.file, args.model_dir, args.top_k)
    except (ValueError, OSError, RuntimeError) as err:
        print(f"binsg: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
