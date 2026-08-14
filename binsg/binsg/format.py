"""The `.bsg` binary file format (v2): a header, a flat matrix of packed
binary embedding vectors, an entry index (which file and line each
vector came from), a file manifest (for incremental re-indexing), and a
blob of raw text (entry lines, then file paths).

```
[ header: 32 bytes                                                ]
[ bit matrix: num_entries * word_count u64 words, little-endian    ]
[ entry index: num_entries * EntryRecord (20 bytes each)           ]
[ file manifest: num_files * FileRecord (36 bytes each)            ]
[ text blob: entry texts, then file paths, all raw UTF-8           ]
```

This is a byte-for-byte-compatible port of the Rust format: a .bsg file
written by the Rust CLI can be opened by this module and vice versa.

One genuine zero-copy win survives the port, worth calling out since
turbogrep and zero_copy_json elsewhere in this collection both had to
explain why Python *can't* replicate Rust's zero-copy string slicing:
`numpy.frombuffer` over an `mmap` object creates an array that views the
mapped memory directly, with no copy -- the same trick Rust's
`bytemuck::try_cast_slice` performs on the mmap'd bytes. `BsgFile.matrix()`
below returns exactly that kind of view. Individual entry/file text
lookups, by contrast, do copy (via bytes slicing + decode), same
tradeoff as elsewhere in this collection, since UTF-8 decoding
necessarily produces a new object.

Same little-endian-host assumption as the Rust version: this reads the
bit matrix back as a native little-endian view with no byte-swap pass,
which is safe on essentially every desktop/server CPU in use today
(x86-64 and ARM64 are both little-endian).
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"BSG2"
HEADER_LEN = 32
_ENTRY_RECORD_LEN = 20  # file_index:u32 + line:u32 + text_offset:u64 + text_len:u32
_FILE_RECORD_LEN = 36  # hash:u64 + path_offset:u64 + path_len:u32 + entry_start:u64 + entry_count:u64

# All little-endian, matching the Rust version's explicit to_le_bytes() calls.
_HEADER_STRUCT = struct.Struct("<4sIIQQI")  # magic, dim_bits, word_count, num_entries, num_files, pad
_ENTRY_STRUCT = struct.Struct("<IIQI")  # file_index, line_number, text_offset, text_len
_FILE_STRUCT = struct.Struct("<QQIQQ")  # hash, path_offset, path_len, entry_start, entry_count


def quantize(vector: list[float]) -> list[int]:
    """Turns a raw embedding vector into a packed binary vector: bit `i`
    is 1 if vector[i] > 0.0, else 0. Returned as a list of 64-bit words.
    """
    word_count = (len(vector) + 63) // 64
    words = [0] * word_count
    for i, v in enumerate(vector):
        if v > 0.0:
            words[i // 64] |= 1 << (i % 64)
    return words


def hamming_distance(a: list[int], b: list[int]) -> int:
    """Hamming distance between two equal-length packed bit vectors.
    Lower means more similar. `int.bit_count()` (3.10+) compiles down to
    a fast popcount, the same role `u64::count_ones()` plays in Rust.
    """
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


@dataclass
class LineEntry:
    """One embedded line, ready to be written into a FileBlock."""

    line_number: int
    text: str
    bits: list[int]


@dataclass
class FileBlock:
    """All the lines belonging to one source file, plus the content hash
    used to decide, on the next index run, whether this file needs
    re-embedding at all.
    """

    path: str
    hash: int
    lines: list[LineEntry] = field(default_factory=list)


def write_bsg_file(path: Path, dim_bits: int, files: list[FileBlock]) -> None:
    """Writes a `.bsg` file. Grouping entries by FileBlock (rather than a
    flat entry list with a caller-supplied file index) makes it
    structurally impossible to write an entry index that disagrees with
    the file manifest's entry ranges -- the ranges are derived here, not
    asserted by the caller.
    """
    word_count = (dim_bits + 63) // 64
    num_entries = sum(len(f.lines) for f in files)

    for file in files:
        for line in file.lines:
            if len(line.bits) != word_count:
                raise ValueError(
                    f"entry has {len(line.bits)} words, expected {word_count} for {dim_bits} bits"
                )

    with open(path, "wb") as out:
        out.write(
            _HEADER_STRUCT.pack(MAGIC, dim_bits, word_count, num_entries, len(files), 0)
        )

        # Bit matrix. Flattened into one numpy array and written in a
        # single call rather than word-by-word, which matters once
        # num_entries gets into the hundreds of thousands.
        if num_entries > 0 and word_count > 0:
            flat_words = np.fromiter(
                (word for file in files for line in file.lines for word in line.bits),
                dtype="<u8",
                count=num_entries * word_count,
            )
            out.write(flat_words.tobytes())

        text_offset = 0
        entry_text_spans: list[tuple[int, int]] = []
        for file in files:
            for line in file.lines:
                text_len = len(line.text.encode("utf-8"))
                entry_text_spans.append((text_offset, text_len))
                text_offset += text_len
        path_blob_start = text_offset

        entry_i = 0
        for file_index, file in enumerate(files):
            for line in file.lines:
                offset, length = entry_text_spans[entry_i]
                out.write(_ENTRY_STRUCT.pack(file_index, line.line_number, offset, length))
                entry_i += 1

        path_offset = path_blob_start
        entry_start = 0
        for file in files:
            out.write(
                _FILE_STRUCT.pack(file.hash, path_offset, len(file.path.encode("utf-8")), entry_start, len(file.lines))
            )
            path_offset += len(file.path.encode("utf-8"))
            entry_start += len(file.lines)

        for file in files:
            for line in file.lines:
                out.write(line.text.encode("utf-8"))
        for file in files:
            out.write(file.path.encode("utf-8"))


class BsgFile:
    """A `.bsg` file opened via mmap, ready for searching or for use as
    the "previous index" input to an incremental re-index.

    Use as a context manager, or call close() explicitly when done --
    the underlying mmap and file descriptor stay open (and, on some
    platforms, block deletion or truncation of the file) until then.
    """

    def __init__(self, path: Path) -> None:
        self._fh = open(path, "rb")
        try:
            self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:
            # mmap.mmap raises ValueError ("cannot mmap an empty file")
            # for a zero-length file; treat that the same as any other
            # too-small-to-be-a-.bsg-file case below.
            self._fh.close()
            raise ValueError("file too small to contain a .bsg header") from None

        if len(self._mmap) < HEADER_LEN:
            self._mmap.close()
            self._fh.close()
            raise ValueError("file too small to contain a .bsg header")

        magic, dim_bits, word_count, num_entries, num_files, _pad = _HEADER_STRUCT.unpack_from(
            self._mmap, 0
        )
        if magic != MAGIC:
            self._mmap.close()
            self._fh.close()
            raise ValueError("not a .bsg v2 file (bad magic bytes)")

        matrix_offset = HEADER_LEN
        matrix_len = num_entries * word_count * 8
        entry_index_offset = matrix_offset + matrix_len
        entry_index_len = num_entries * _ENTRY_RECORD_LEN
        file_manifest_offset = entry_index_offset + entry_index_len
        file_manifest_len = num_files * _FILE_RECORD_LEN
        text_blob_offset = file_manifest_offset + file_manifest_len

        if len(self._mmap) < text_blob_offset:
            self._mmap.close()
            self._fh.close()
            raise ValueError("file is truncated relative to what its own header describes")

        self.dim_bits = dim_bits
        self.word_count = word_count
        self.num_entries = num_entries
        self.num_files = num_files
        self._matrix_offset = matrix_offset
        self._entry_index_offset = entry_index_offset
        self._file_manifest_offset = file_manifest_offset
        self._text_blob_offset = text_blob_offset

        # A zero-copy view directly into the memory-mapped file -- see
        # the module docstring. Shape (num_entries, word_count), dtype
        # uint64.
        self._matrix = np.frombuffer(
            self._mmap,
            dtype="<u8",
            count=num_entries * word_count,
            offset=matrix_offset,
        ).reshape(num_entries, word_count)

    def matrix(self) -> np.ndarray:
        """The packed bit matrix, a zero-copy view into the memory-mapped
        file: num_entries rows of word_count uint64 words each.
        """
        return self._matrix

    def _entry_record(self, i: int) -> tuple[int, int, int, int]:
        off = self._entry_index_offset + i * _ENTRY_RECORD_LEN
        return _ENTRY_STRUCT.unpack_from(self._mmap, off)

    def entry_file_index(self, i: int) -> int:
        return self._entry_record(i)[0]

    def entry_line(self, i: int) -> int:
        return self._entry_record(i)[1]

    def entry_text(self, i: int) -> str:
        _, _, offset, length = self._entry_record(i)
        start = self._text_blob_offset + offset
        return bytes(self._mmap[start : start + length]).decode("utf-8")

    def _file_record(self, i: int) -> tuple[int, int, int, int, int]:
        off = self._file_manifest_offset + i * _FILE_RECORD_LEN
        return _FILE_STRUCT.unpack_from(self._mmap, off)

    def file_hash(self, i: int) -> int:
        return self._file_record(i)[0]

    def file_path(self, i: int) -> str:
        _, offset, length, _, _ = self._file_record(i)
        start = self._text_blob_offset + offset
        return bytes(self._mmap[start : start + length]).decode("utf-8")

    def file_entry_range(self, i: int) -> tuple[int, int]:
        """The (start, count) range of entry indices belonging to file i."""
        _, _, _, entry_start, entry_count = self._file_record(i)
        return entry_start, entry_count

    def close(self) -> None:
        # The numpy array in self._matrix holds an active "buffer export"
        # on the mmap for as long as the array object exists -- mmap.close()
        # raises BufferError while that export is outstanding, regardless
        # of whether any caller still has their own reference to the
        # array. Dropping our own reference here is what releases it.
        self._matrix = None
        self._mmap.close()
        self._fh.close()

    def __enter__(self) -> "BsgFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
