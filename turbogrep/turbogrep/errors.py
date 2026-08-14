"""Errors raised while walking directories or searching individual files.

Kept separate from any top-level "something went catastrophically wrong"
handling in main.py, mirroring the Rust version's split between
SearchError (this module) and anyhow::Error at the application boundary.
"""

from __future__ import annotations

from pathlib import Path


class SearchError(Exception):
    """Base class for recoverable per-file search errors."""


class OpenFileError(SearchError):
    def __init__(self, path: Path, source: OSError) -> None:
        self.path = path
        self.source = source
        super().__init__(f"could not open '{path}': {source}")


class MetadataError(SearchError):
    def __init__(self, path: Path, source: OSError) -> None:
        self.path = path
        self.source = source
        super().__init__(f"could not read metadata for '{path}': {source}")


class MmapError(SearchError):
    def __init__(self, path: Path, source: OSError) -> None:
        self.path = path
        self.source = source
        super().__init__(f"could not memory map '{path}': {source}")


class InvalidPatternError(SearchError):
    def __init__(self, pattern: str, source: Exception) -> None:
        self.pattern = pattern
        self.source = source
        super().__init__(f"'{pattern}' is not a valid pattern: {source}")
