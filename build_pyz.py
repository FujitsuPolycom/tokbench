#!/usr/bin/env python3
"""Package tokbench into a single portable zero-dependency `.pyz` executable.

Run the single file directly on Linux, macOS, or Windows (Python 3.10+):
    python3 tokbench.pyz
    python3 tokbench.pyz http://127.0.0.1:8000
"""

from __future__ import annotations

import shutil
import tempfile
import zipapp
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(output_path: Path | None = None) -> Path:
    out = output_path or (ROOT / "tokbench.pyz")
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "pkg"
        shutil.copytree(
            ROOT / "tokbench",
            stage / "tokbench",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        zipapp.create_archive(
            stage,
            target=out,
            interpreter="/usr/bin/env python3",
            main="tokbench.cli:main",
            compressed=True,
        )
    return out


if __name__ == "__main__":
    dest = build()
    print(f"Built portable single-file executable: {dest} ({dest.stat().st_size:,} bytes)")
