"""turbogrep: a multi-threaded, memory-mapped text search tool.

Ported from the original Rust project (clap + rayon + memmap2 + regex).
This package mirrors the original module layout (cli, walker, searcher,
output, errors) so anyone who knows the Rust source can find their way
around the Python version.

Rust used OS threads via rayon for CPU-bound regex work across cores.
Python's GIL means plain threads can't do that, so this port uses
ProcessPoolExecutor for real multi-core scaling instead; see main.py.
"""

__version__ = "0.1.0"
