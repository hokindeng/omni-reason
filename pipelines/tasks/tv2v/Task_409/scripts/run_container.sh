#!/usr/bin/env bash
set -euo pipefail

TASK409_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK409_REPOSITORY_ROOT=$(cd "$TASK409_TASK_ROOT/../../.." && pwd)
TASK409_RELATIVE_ROOT=${TASK409_TASK_ROOT#"$TASK409_REPOSITORY_ROOT"/}
TASK409_IMAGE=${TASK409_IMAGE:-task409-analytic-communicating-vessels:0.2.0}
TASK409_OUTPUT_ROOT=""
TASK409_REPORT_PATH=""
TASK409_CONTAINER_ARGS=()

while (($#)); do
  case "$1" in
    --output-root)
      if (($# < 2)); then
        printf '%s\n' '--output-root requires a host path' >&2
        exit 2
      fi
      TASK409_OUTPUT_ROOT=$2
      TASK409_CONTAINER_ARGS+=(--output-root /task409-output)
      shift 2
      ;;
    --output-root=*)
      TASK409_OUTPUT_ROOT=${1#*=}
      TASK409_CONTAINER_ARGS+=(--output-root /task409-output)
      shift
      ;;
    --report)
      if (($# < 2)); then
        printf '%s\n' '--report requires a host path' >&2
        exit 2
      fi
      TASK409_REPORT_PATH=$2
      TASK409_CONTAINER_ARGS+=(--report /task409-report/report.json)
      shift 2
      ;;
    --report=*)
      TASK409_REPORT_PATH=${1#*=}
      TASK409_CONTAINER_ARGS+=(--report /task409-report/report.json)
      shift
      ;;
    *)
      TASK409_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK409_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required for the container wrapper' >&2
  exit 2
fi

TASK409_GIT_STATUS=$(git -C "$TASK409_REPOSITORY_ROOT" status \
  --porcelain=v1 --untracked-files=all)
if [[ -n "$TASK409_GIT_STATUS" ]]; then
  printf '%s\n' 'formal container generation requires a clean host worktree' >&2
  exit 1
fi
TASK409_PRODUCING_COMMIT=$(git -C "$TASK409_REPOSITORY_ROOT" rev-parse HEAD)
if [[ ! "$TASK409_PRODUCING_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'host HEAD is not a full lowercase commit SHA' >&2
  exit 1
fi
TASK409_CONTAINER_ARGS+=(--producing-commit "$TASK409_PRODUCING_COMMIT")
mkdir -p "$TASK409_OUTPUT_ROOT"
TASK409_OUTPUT_ROOT=$(cd "$TASK409_OUTPUT_ROOT" && pwd -P)

TASK409_DOCKER_MOUNTS=(--volume "$TASK409_REPOSITORY_ROOT:/workspace:ro")
TASK409_DOCKER_MOUNTS+=(--volume "$TASK409_OUTPUT_ROOT:/task409-output")
if [[ $(uname -s) == "Darwin" ]]; then
  TASK409_DOCKER_USER_ARGS=(--user 0:0)
else
  TASK409_DOCKER_USER_ARGS=(--user "$(id -u):$(id -g)")
fi
if [[ -n "$TASK409_REPORT_PATH" ]]; then
  TASK409_REPORT_PARENT=$(dirname "$TASK409_REPORT_PATH")
  TASK409_REPORT_BASENAME=$(basename "$TASK409_REPORT_PATH")
  mkdir -p "$TASK409_REPORT_PARENT"
  TASK409_REPORT_PARENT=$(cd "$TASK409_REPORT_PARENT" && pwd -P)
  TASK409_DOCKER_MOUNTS+=(--volume "$TASK409_REPORT_PARENT:/task409-report")
  if [[ "$TASK409_REPORT_BASENAME" != "report.json" ]]; then
    printf '%s\n' 'container reports must use the filename report.json' >&2
    exit 2
  fi
fi

if ! docker image inspect "$TASK409_IMAGE" >/dev/null 2>&1; then
  if docker buildx version >/dev/null 2>&1; then
    DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
      --tag "$TASK409_IMAGE" "$TASK409_TASK_ROOT"
  else
    DOCKER_BUILDKIT=0 docker build --platform linux/amd64 \
      --tag "$TASK409_IMAGE" "$TASK409_TASK_ROOT"
  fi
fi

docker run --rm --platform linux/amd64 \
  "${TASK409_DOCKER_USER_ARGS[@]}" \
  "${TASK409_DOCKER_MOUNTS[@]}" \
  --workdir "/workspace/$TASK409_RELATIVE_ROOT" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK409_CLEAN_CHECKOUT_COMMIT="$TASK409_PRODUCING_COMMIT" \
  "$TASK409_IMAGE" \
  python3 scripts/generate.py --formal "${TASK409_CONTAINER_ARGS[@]}"
