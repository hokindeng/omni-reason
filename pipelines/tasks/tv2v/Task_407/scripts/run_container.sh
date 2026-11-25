#!/usr/bin/env bash
set -euo pipefail
TASK407_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK407_REPO=$(git -C "$TASK407_ROOT" rev-parse --show-toplevel)
TASK407_RELATIVE=${TASK407_ROOT#"$TASK407_REPO/"}
TASK407_OUTPUT=${1:?Usage: bash scripts/run_container.sh /absolute/output-parent [generate arguments]}
shift
TASK407_DEVELOPMENT=false
for TASK407_ARG in "$@"; do
  if [[ "$TASK407_ARG" == --development ]]; then TASK407_DEVELOPMENT=true; fi
done
TASK407_HEAD=$(git -C "$TASK407_REPO" rev-parse HEAD)
if [[ "$TASK407_DEVELOPMENT" == false ]]; then
  if [[ -n $(git -C "$TASK407_REPO" status --porcelain=v1 --untracked-files=all) ]]; then
    printf '%s\n' 'Formal generation requires a clean checkout' >&2
    exit 1
  fi
  TASK407_PROVENANCE_ENV="TASK407_CLEAN_CHECKOUT_COMMIT=$TASK407_HEAD"
else
  TASK407_PROVENANCE_ENV="TASK407_DEVELOPMENT_COMMIT=$TASK407_HEAD"
fi
mkdir -p "$TASK407_OUTPUT"
TASK407_OUTPUT=$(cd "$TASK407_OUTPUT" && pwd -P)
TASK407_IMAGE=${TASK407_IMAGE:-task407-circuit-connectivity:0.1.0}
if ! docker image inspect "$TASK407_IMAGE" >/dev/null 2>&1; then
  docker build --platform linux/amd64 --tag "$TASK407_IMAGE" "$TASK407_ROOT"
fi
docker run --rm --platform linux/amd64 \
  --volume "$TASK407_REPO:/workspace:ro" --volume "$TASK407_OUTPUT:/output" \
  --workdir "/workspace/$TASK407_RELATIVE" --env "$TASK407_PROVENANCE_ENV" \
  "$TASK407_IMAGE" python3 scripts/generate.py --output-root /output/samples "$@"
