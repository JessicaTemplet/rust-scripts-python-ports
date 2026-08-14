# RustUsefulScripts — Python ports

Python 3.13 ports of the five Rust projects in `RustUsefulScripts`. All five have their original test suites ported over and passing (67 tests total). Each project folder is self-contained and runnable on its own.

## What's here

| Folder | Original | Port quality |
|---|---|---|
| `resp_kv_store/` | Redis-compatible RESP key-value server (tokio) | Faithful — asyncio maps directly onto tokio's async model |
| `turbogrep/` | Multi-threaded, memory-mapped grep clone (rayon) | Faithful — uses `mmap` + `ProcessPoolExecutor` in place of rayon, zero external dependencies |
| `zero_copy_json/` | Hand-written JSON parser with zero-copy string borrowing | Conceptual — Python strings can't borrow the way Rust `&str` can, so this keeps the algorithmic shape but not the zero-allocation guarantee (see the module docstring) |
| `rust_internals/` | A bump-allocation arena + a hand-built thread pool | Mixed — the thread pool is faithful (Python has real mutexes/condvars/futures); the memory arena is necessarily conceptual, since Python has no raw memory layout control (see the module docstring) |
| `binsg/` | Local semantic grep: binary-quantized embedding search (candle + rayon + mmap) | Faithful engine (file format, indexer, search), idiomatic swap on the embedding backend (`sentence-transformers` in place of hand-rolled candle/BERT) |

## Running tests

Each folder's tests use only `unittest` (stdlib), so no test runner needs installing:

```sh
cd resp_kv_store    && python3 -m unittest discover -p "test_*.py" -v
cd turbogrep         && python3 -m unittest discover -p "test_*.py" -v
cd zero_copy_json    && python3 -m unittest discover -p "test_*.py" -v
cd rust_internals    && python3 -m unittest discover -p "test_*.py" -v
cd binsg             && pip install -r requirements.txt && python3 -m unittest discover -p "test_*.py" -v
```

`binsg` is the only one with non-stdlib dependencies (`numpy`, `pathspec`); the other four run on a bare Python 3.13 install.

## Where the ports are literal vs. conceptual

Two of these projects (`rust_internals`'s `memory_arena`, and `zero_copy_json`) exist specifically to demonstrate low-level Rust techniques — manual memory layout, raw pointers, zero-copy string slicing — that don't have a literal Python equivalent, since CPython manages memory itself and has no borrowed-slice type. Rather than skip those, each was ported as a best-effort conceptual equivalent: same public API and behavior, with the module's docstring explaining exactly where and why the underlying performance technique doesn't carry over, and what Python does instead. Look for the long docstrings at the top of `rust_internals/memory_arena.py` and `zero_copy_json/zero_copy_json.py` for the full reasoning.

Everything else (`resp_kv_store`, `turbogrep`, `rust_internals/thread_pool`, and `binsg`'s file format / indexer / search) is a faithful, fully-working port — same behavior, idiomatic Python instead of a line-by-line translation.

## Notable design choices per project

- **resp_kv_store** — `asyncio` in place of tokio; RESP wire protocol handling is unchanged.
- **turbogrep** — `mmap` for reading files (as in the original), `ProcessPoolExecutor` in place of rayon's thread pool since Python threads can't parallelize CPU-bound regex work across cores (the GIL). Highlighting is done on raw bytes rather than decoded text, since match byte-offsets from the regex engine don't line up with Python `str` indices once a line has any multi-byte UTF-8 characters — a subtlety worth knowing about if you ever port regex-based tooling like this yourself.
- **zero_copy_json** — parsed values use plain Python types (`None`/`bool`/`float`/`str`/`list`/`dict`) instead of a custom `Value` enum; Python's dicts already preserve key order, so the Rust version's `Vec<(key, value)>` workaround isn't needed.
- **rust_internals/thread_pool** — `queue.Queue` + `threading.Condition` + `concurrent.futures.Future` in place of the hand-rolled mutex/channel/condvar plumbing. Real concurrency for I/O-bound jobs; CPU-bound pure-Python jobs are still GIL-limited (noted in the module docstring, with a pointer to `ProcessPoolExecutor` for that case).
- **rust_internals/memory_arena** — kept the external API (`alloc`, `reset`, `chunk_count`) and the "everything frees at once" model, but storage is a plain Python list grouped into size-tracked chunks rather than a raw byte buffer, since Python objects can't be embedded into a byte buffer the way `T: Sized` Rust values can.
- **binsg** — the file format is byte-for-byte compatible with the Rust version's `.bsg` files. The bit matrix is read via `numpy.frombuffer` over an `mmap`, which actually *is* zero-copy in Python (this is the one place in the whole collection where that's true — worth contrasting with `zero_copy_json`'s docstring). Hamming-distance search is vectorized with numpy instead of parallelized with rayon, since numpy pushes the loop into C and sidesteps the GIL question entirely. Content hashing uses `hashlib.blake2b` rather than Python's built-in `hash()`, because `hash()` on strings is randomized per-process by default and the incremental indexer needs a hash that's stable across separate runs. The embedding backend is `sentence-transformers` in place of hand-rolled candle/BERT/tokenizers code, since sentence-transformers already implements the exact pipeline (tokenize, forward pass, mean-pool, download-on-first-use) the Rust version built from scratch.
