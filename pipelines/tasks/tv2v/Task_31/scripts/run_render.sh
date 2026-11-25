#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Compatibility wrapper.  It keeps all writes local unless --upload is passed
# explicitly to the Python batch driver.
python3 "${ROOT}/src/pipeline/batch.py" "$@"
