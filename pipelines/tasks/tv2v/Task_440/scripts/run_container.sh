#!/usr/bin/env bash
set -euo pipefail

TASK440_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK440_REPOSITORY_ROOT=$(cd "$TASK440_TASK_ROOT/../../.." && pwd)
TASK440_RELATIVE_ROOT=${TASK440_TASK_ROOT#"$TASK440_REPOSITORY_ROOT"/}
TASK440_IMAGE=${TASK440_IMAGE:-task440-deformable-strain:0.1.1}
TASK440_OUTPUT_ROOT=""
TASK440_REPORT_PATH=""
TASK440_CONTAINER_ARGS=()

while (($#)); do
  case "$1" in
    --output-root)
      TASK440_OUTPUT_ROOT=$2
      TASK440_CONTAINER_ARGS+=(--output-root /task440-output)
      shift 2
      ;;
    --report)
      TASK440_REPORT_PATH=$2
      TASK440_CONTAINER_ARGS+=(--report /task440-report/report.json)
      shift 2
      ;;
    *)
      TASK440_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK440_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required' >&2
  exit 2
fi
TASK440_GIT_STATUS=$(git -C "$TASK440_REPOSITORY_ROOT" status --porcelain=v1 --untracked-files=all)
if [[ -n "$TASK440_GIT_STATUS" ]]; then
  printf '%s\n' 'formal container generation requires a clean host worktree' >&2
  exit 1
fi
TASK440_PRODUCING_COMMIT=$(git -C "$TASK440_REPOSITORY_ROOT" rev-parse HEAD)
if [[ ! "$TASK440_PRODUCING_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'host HEAD is not a full lowercase commit SHA' >&2
  exit 1
fi

mkdir -p "$TASK440_OUTPUT_ROOT"
TASK440_OUTPUT_ROOT=$(cd "$TASK440_OUTPUT_ROOT" && pwd -P)
TASK440_MOUNTS=(--volume "$TASK440_REPOSITORY_ROOT:/workspace:ro" --volume "$TASK440_OUTPUT_ROOT:/task440-output")
if [[ -n "$TASK440_REPORT_PATH" ]]; then
  TASK440_REPORT_PARENT=$(dirname "$TASK440_REPORT_PATH")
  mkdir -p "$TASK440_REPORT_PARENT"
  TASK440_REPORT_PARENT=$(cd "$TASK440_REPORT_PARENT" && pwd -P)
  TASK440_MOUNTS+=(--volume "$TASK440_REPORT_PARENT:/task440-report")
fi
if [[ $(uname -s) == "Darwin" ]]; then
  TASK440_USER_ARGS=(--user 0:0)
else
  TASK440_USER_ARGS=(--user "$(id -u):$(id -g)")
fi

if ! docker image inspect "$TASK440_IMAGE" >/dev/null 2>&1; then
  DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --tag "$TASK440_IMAGE" "$TASK440_TASK_ROOT"
fi
docker run --rm --platform linux/amd64 \
  "${TASK440_USER_ARGS[@]}" "${TASK440_MOUNTS[@]}" \
  --workdir "/workspace/$TASK440_RELATIVE_ROOT" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK440_CLEAN_CHECKOUT_COMMIT="$TASK440_PRODUCING_COMMIT" \
  "$TASK440_IMAGE" python3 scripts/generate.py --formal \
  --producing-commit "$TASK440_PRODUCING_COMMIT" "${TASK440_CONTAINER_ARGS[@]}"
