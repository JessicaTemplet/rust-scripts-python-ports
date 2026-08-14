#!/usr/bin/env python3
"""Convenience entry point: `python tgrep.py <pattern> [paths...]`."""

import sys

from turbogrep.main import main

if __name__ == "__main__":
    sys.exit(main())
