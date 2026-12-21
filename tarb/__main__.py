"""Allow running TARB via `python -m tarb`."""

from tarb.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
