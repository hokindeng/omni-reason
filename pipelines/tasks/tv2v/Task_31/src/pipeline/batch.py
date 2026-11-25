"""Compatibility import for the retired group-based batch driver."""

from .pipeline import main

__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
