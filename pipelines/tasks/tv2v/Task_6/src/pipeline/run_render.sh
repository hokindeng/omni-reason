#!/bin/bash
# Compatibility wrapper for the standard deterministic entry point.
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
exec python3 "$TASK_ROOT/scripts/generate.py" "$@"
