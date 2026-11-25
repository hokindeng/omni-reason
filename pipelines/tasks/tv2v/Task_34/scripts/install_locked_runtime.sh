#!/usr/bin/env bash
set -euo pipefail

task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${1:-python3}"

"${python_bin}" -m pip install --no-deps -r "${task_root}/requirements-lock.txt"

# rtmlib's package metadata names the two GUI OpenCV distributions. The sealed
# worker intentionally supplies the single headless contrib wheel instead. Fail
# closed on every dependency problem except those two known metadata-only lines.
check_output="$("${python_bin}" -m pip check 2>&1 || true)"
unexpected="$(printf '%s\n' "${check_output}" | grep -v -E \
  '^rtmlib 0\.0\.16 requires opencv-(contrib-)?python, which is not installed\.$' | \
  grep -v -E '^No broken requirements found\.$' || true)"
if [[ -n "${unexpected}" ]]; then
  printf '%s\n' "${check_output}" >&2
  exit 1
fi

"${python_bin}" "${task_root}/scripts/verify_pose_runtime.py"
