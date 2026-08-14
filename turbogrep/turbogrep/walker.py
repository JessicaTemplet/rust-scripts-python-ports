"""Directory walking and file filtering, mirroring the original walkdir-based module."""

from __future__ import annotations

import os
from pathlib import Path

# Directories skipped by default, mirroring the "noise" ripgrep and similar
# tools exclude unless the user explicitly opts in with --hidden.
DEFAULT_IGNORED_DIRS = {
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vscode",
}


def _is_hidden(name: str) -> bool:
    return name.startswith(".") and name not in (".", "..")


def _matches_extension(path: Path, extensions: list[str]) -> bool:
    if not extensions:
        return True
    ext = path.suffix.lstrip(".")
    if not ext:
        return False
    wanted = {want.lstrip(".") for want in extensions}
    return ext in wanted


def collect_files(roots: list[str], include_hidden: bool, extensions: list[str]) -> list[Path]:
    """Walks the given root paths and returns every regular file that should
    be searched, applying the hidden-file and extension filters along the
    way. A single file passed directly on the command line is always
    included, even if it would otherwise be filtered out, since that is an
    explicit request from the user.
    """
    files: list[Path] = []

    for root_str in roots:
        root = Path(root_str)

        if root.is_file():
            files.append(root)
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            if not include_hidden:
                dirnames[:] = [
                    d for d in dirnames if not _is_hidden(d) and d not in DEFAULT_IGNORED_DIRS
                ]

            for filename in filenames:
                if not include_hidden and (_is_hidden(filename)):
                    # Only directory names are filtered against the ignore
                    # list; hidden *files* are skipped the same way hidden
                    # directories are, unless --hidden was passed.
                    continue
                path = Path(dirpath) / filename
                if path.is_file() and _matches_extension(path, extensions):
                    files.append(path)

    return files
