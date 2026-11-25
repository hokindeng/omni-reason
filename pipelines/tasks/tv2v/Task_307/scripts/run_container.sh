#!/usr/bin/env bash
set -euo pipefail

TASK307_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK307_REPOSITORY_ROOT=$(cd "$TASK307_TASK_ROOT/../../.." && pwd)
TASK307_IMAGE=${TASK307_IMAGE:-task307-kubric:0.1.8-2023}
TASK307_EXPECTED_IMAGE_ID=sha256:aef1664e0414b06c8e1adc7095e9a51705ad74678843a19a101cfa402611ad48

TASK307_OUTPUT_ROOT=""
TASK307_CONTAINER_ARGS=()
while (($#)); do
  case "$1" in
    --output-root)
      if (($# < 2)); then
        printf '%s\n' '--output-root requires a host path' >&2
        exit 2
      fi
      TASK307_OUTPUT_ROOT=$2
      TASK307_CONTAINER_ARGS+=(--output-root /task307-output)
      shift 2
      ;;
    --output-root=*)
      TASK307_OUTPUT_ROOT=${1#*=}
      TASK307_CONTAINER_ARGS+=(--output-root /task307-output)
      shift
      ;;
    *)
      TASK307_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done
if [[ -z "$TASK307_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required' >&2
  exit 2
fi
mkdir -p "$TASK307_OUTPUT_ROOT"
TASK307_OUTPUT_ROOT=$(cd "$TASK307_OUTPUT_ROOT" && pwd -P)

if ! docker image inspect "$TASK307_IMAGE" >/dev/null 2>&1; then
  docker build --provenance=false --platform linux/amd64 \
    --tag "$TASK307_IMAGE" "$TASK307_TASK_ROOT"
fi
TASK307_OBSERVED_IMAGE_ID=$(docker image inspect "$TASK307_IMAGE" --format '{{.Id}}')
if [[ "$TASK307_OBSERVED_IMAGE_ID" != "$TASK307_EXPECTED_IMAGE_ID" ]]; then
  printf 'derived image mismatch: expected %s, observed %s\n' \
    "$TASK307_EXPECTED_IMAGE_ID" "$TASK307_OBSERVED_IMAGE_ID" >&2
  exit 1
fi
docker run --rm --platform linux/amd64 \
  --user "$(id -u):$(id -g)" \
  --volume "$TASK307_REPOSITORY_ROOT:/workspace:ro" \
  --volume "$TASK307_OUTPUT_ROOT:/task307-output" \
  --workdir "/workspace/generators/not_ready/Task_307_point_trajectory_tracking_visualization_data-generator" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK307_KUBRIC_ROOT=/opt/kubric \
  "$TASK307_IMAGE" \
  python3 scripts/generate.py "${TASK307_CONTAINER_ARGS[@]}"
