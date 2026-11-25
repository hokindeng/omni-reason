#!/usr/bin/env bash
set -euo pipefail

TASK618_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK618_REPOSITORY_ROOT=$(cd "$TASK618_TASK_ROOT/../../.." && pwd)
TASK618_RELATIVE_ROOT=${TASK618_TASK_ROOT#"$TASK618_REPOSITORY_ROOT"/}
TASK618_IMAGE=${TASK618_IMAGE:-task618-calibrated-product:0.1.0}
TASK618_OUTPUT_ROOT=""
TASK618_REPORT_PATH=""
TASK618_CONTAINER_ARGS=()

while (($#)); do
  case "$1" in
    --output-root)
      if (($# < 2)); then
        printf '%s\n' '--output-root requires a host path' >&2
        exit 2
      fi
      TASK618_OUTPUT_ROOT=$2
      TASK618_CONTAINER_ARGS+=(--output-root /task618-output)
      shift 2
      ;;
    --output-root=*)
      TASK618_OUTPUT_ROOT=${1#*=}
      TASK618_CONTAINER_ARGS+=(--output-root /task618-output)
      shift
      ;;
    --report)
      if (($# < 2)); then
        printf '%s\n' '--report requires a host path' >&2
        exit 2
      fi
      TASK618_REPORT_PATH=$2
      TASK618_CONTAINER_ARGS+=(--report /task618-report/report.json)
      shift 2
      ;;
    --report=*)
      TASK618_REPORT_PATH=${1#*=}
      TASK618_CONTAINER_ARGS+=(--report /task618-report/report.json)
      shift
      ;;
    *)
      TASK618_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK618_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required for the container wrapper' >&2
  exit 2
fi
TASK618_GIT_STATUS=$(git -C "$TASK618_REPOSITORY_ROOT" status --porcelain=v1 --untracked-files=all)
if [[ -n "$TASK618_GIT_STATUS" ]]; then
  printf '%s\n' 'formal container generation requires a clean host worktree' >&2
  exit 1
fi
TASK618_PRODUCING_COMMIT=$(git -C "$TASK618_REPOSITORY_ROOT" rev-parse HEAD)
if [[ ! "$TASK618_PRODUCING_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'host HEAD is not a full lowercase commit SHA' >&2
  exit 1
fi
TASK618_CONTAINER_ARGS+=(--producing-commit "$TASK618_PRODUCING_COMMIT")
mkdir -p "$TASK618_OUTPUT_ROOT"
TASK618_OUTPUT_ROOT=$(cd "$TASK618_OUTPUT_ROOT" && pwd -P)

TASK618_DOCKER_MOUNTS=(--volume "$TASK618_REPOSITORY_ROOT:/workspace:ro")
TASK618_DOCKER_MOUNTS+=(--volume "$TASK618_OUTPUT_ROOT:/task618-output")
if [[ $(uname -s) == "Darwin" ]]; then
  TASK618_DOCKER_USER_ARGS=(--user 0:0)
else
  TASK618_DOCKER_USER_ARGS=(--user "$(id -u):$(id -g)")
fi
if [[ -n "$TASK618_REPORT_PATH" ]]; then
  TASK618_REPORT_PARENT=$(dirname "$TASK618_REPORT_PATH")
  TASK618_REPORT_BASENAME=$(basename "$TASK618_REPORT_PATH")
  mkdir -p "$TASK618_REPORT_PARENT"
  TASK618_REPORT_PARENT=$(cd "$TASK618_REPORT_PARENT" && pwd -P)
  TASK618_DOCKER_MOUNTS+=(--volume "$TASK618_REPORT_PARENT:/task618-report")
  if [[ "$TASK618_REPORT_BASENAME" != "report.json" ]]; then
    printf '%s\n' 'container reports must use filename report.json' >&2
    exit 2
  fi
fi

if ! docker image inspect "$TASK618_IMAGE" >/dev/null 2>&1; then
  DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --tag "$TASK618_IMAGE" "$TASK618_TASK_ROOT"
fi
docker run --rm --platform linux/amd64 \
  "${TASK618_DOCKER_USER_ARGS[@]}" \
  "${TASK618_DOCKER_MOUNTS[@]}" \
  --workdir "/workspace/$TASK618_RELATIVE_ROOT" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK618_CLEAN_CHECKOUT_COMMIT="$TASK618_PRODUCING_COMMIT" \
  "$TASK618_IMAGE" \
  python3 scripts/generate.py --formal "${TASK618_CONTAINER_ARGS[@]}"
