"""Allow `python -m tokbench`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
