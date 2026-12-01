#!/usr/bin/env python3
"""Standalone launcher for tokbench (zero external dependencies)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokbench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
