#!/usr/bin/env bash
set -euo pipefail

TASK408_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK408_REPOSITORY_ROOT=$(cd "$TASK408_TASK_ROOT/../../.." && pwd)
TASK408_RELATIVE_ROOT=${TASK408_TASK_ROOT#"$TASK408_REPOSITORY_ROOT"/}
TASK408_IMAGE=${TASK408_IMAGE:-task408-analytic-buoyancy:0.2.1}
TASK408_OUTPUT_ROOT=""
TASK408_REPORT_PATH=""
TASK408_CONTAINER_ARGS=()

while (($#)); do
  case "$1" in
    --output-root)
      if (($# < 2)); then
        printf '%s\n' '--output-root requires a host path' >&2
        exit 2
      fi
      TASK408_OUTPUT_ROOT=$2
      TASK408_CONTAINER_ARGS+=(--output-root /task408-output)
      shift 2
      ;;
    --output-root=*)
      TASK408_OUTPUT_ROOT=${1#*=}
      TASK408_CONTAINER_ARGS+=(--output-root /task408-output)
      shift
      ;;
    --report)
      if (($# < 2)); then
        printf '%s\n' '--report requires a host path' >&2
        exit 2
      fi
      TASK408_REPORT_PATH=$2
      TASK408_CONTAINER_ARGS+=(--report /task408-report/report.json)
      shift 2
      ;;
    --report=*)
      TASK408_REPORT_PATH=${1#*=}
      TASK408_CONTAINER_ARGS+=(--report /task408-report/report.json)
      shift
      ;;
    *)
      TASK408_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK408_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required for the container wrapper' >&2
  exit 2
fi

TASK408_GIT_STATUS=$(git -C "$TASK408_REPOSITORY_ROOT" status \
  --porcelain=v1 --untracked-files=all)
if [[ -n "$TASK408_GIT_STATUS" ]]; then
  printf '%s\n' 'formal container generation requires a clean host worktree' >&2
  exit 1
fi
TASK408_PRODUCING_COMMIT=$(git -C "$TASK408_REPOSITORY_ROOT" rev-parse HEAD)
if [[ ! "$TASK408_PRODUCING_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'host HEAD is not a full lowercase commit SHA' >&2
  exit 1
fi
TASK408_CONTAINER_ARGS+=(--producing-commit "$TASK408_PRODUCING_COMMIT")
mkdir -p "$TASK408_OUTPUT_ROOT"
TASK408_OUTPUT_ROOT=$(cd "$TASK408_OUTPUT_ROOT" && pwd -P)

TASK408_DOCKER_MOUNTS=(--volume "$TASK408_REPOSITORY_ROOT:/workspace:ro")
TASK408_DOCKER_MOUNTS+=(--volume "$TASK408_OUTPUT_ROOT:/task408-output")
if [[ $(uname -s) == "Darwin" ]]; then
  TASK408_DOCKER_USER_ARGS=(--user 0:0)
else
  TASK408_DOCKER_USER_ARGS=(--user "$(id -u):$(id -g)")
fi
if [[ -n "$TASK408_REPORT_PATH" ]]; then
  TASK408_REPORT_PARENT=$(dirname "$TASK408_REPORT_PATH")
  TASK408_REPORT_BASENAME=$(basename "$TASK408_REPORT_PATH")
  mkdir -p "$TASK408_REPORT_PARENT"
  TASK408_REPORT_PARENT=$(cd "$TASK408_REPORT_PARENT" && pwd -P)
  TASK408_DOCKER_MOUNTS+=(--volume "$TASK408_REPORT_PARENT:/task408-report")
  if [[ "$TASK408_REPORT_BASENAME" != "report.json" ]]; then
    printf '%s\n' 'container reports must use the filename report.json' >&2
    exit 2
  fi
fi

if ! docker image inspect "$TASK408_IMAGE" >/dev/null 2>&1; then
  if docker buildx version >/dev/null 2>&1; then
    DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
      --tag "$TASK408_IMAGE" "$TASK408_TASK_ROOT"
  else
    DOCKER_BUILDKIT=0 docker build --platform linux/amd64 \
      --tag "$TASK408_IMAGE" "$TASK408_TASK_ROOT"
  fi
fi

docker run --rm --platform linux/amd64 \
  "${TASK408_DOCKER_USER_ARGS[@]}" \
  "${TASK408_DOCKER_MOUNTS[@]}" \
  --workdir "/workspace/$TASK408_RELATIVE_ROOT" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK408_CLEAN_CHECKOUT_COMMIT="$TASK408_PRODUCING_COMMIT" \
  "$TASK408_IMAGE" \
  python3 scripts/generate.py --formal "${TASK408_CONTAINER_ARGS[@]}"
