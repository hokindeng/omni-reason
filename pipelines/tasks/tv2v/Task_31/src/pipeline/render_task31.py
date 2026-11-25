"""Compatibility import for the retired pre-Workflow-3.5 renderer.

The former group/counter renderer was intentionally replaced because it could
renumber samples, overwrite output, leak annotation text into the prompt, and
emit noncanonical metadata. All invocations now use the formal pipeline CLI.
"""

from .pipeline import main

__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
