#!/usr/bin/env bash
set -euo pipefail

TASK306_TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASK306_REPOSITORY_ROOT=$(cd "$TASK306_TASK_ROOT/../../.." && pwd)
TASK306_RELATIVE_ROOT=${TASK306_TASK_ROOT#"$TASK306_REPOSITORY_ROOT"/}
TASK306_IMAGE=${TASK306_IMAGE:-task306-analytic-raytracer:0.2.0}
TASK306_OUTPUT_ROOT=""
TASK306_REPORT_PATH=""
TASK306_CONTAINER_ARGS=()

while (($#)); do
  case "$1" in
    --output-root)
      if (($# < 2)); then
        printf '%s\n' '--output-root requires a host path' >&2
        exit 2
      fi
      TASK306_OUTPUT_ROOT=$2
      TASK306_CONTAINER_ARGS+=(--output-root /task306-output)
      shift 2
      ;;
    --output-root=*)
      TASK306_OUTPUT_ROOT=${1#*=}
      TASK306_CONTAINER_ARGS+=(--output-root /task306-output)
      shift
      ;;
    --report)
      if (($# < 2)); then
        printf '%s\n' '--report requires a host path' >&2
        exit 2
      fi
      TASK306_REPORT_PATH=$2
      TASK306_CONTAINER_ARGS+=(--report /task306-report/report.json)
      shift 2
      ;;
    --report=*)
      TASK306_REPORT_PATH=${1#*=}
      TASK306_CONTAINER_ARGS+=(--report /task306-report/report.json)
      shift
      ;;
    *)
      TASK306_CONTAINER_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK306_OUTPUT_ROOT" ]]; then
  printf '%s\n' '--output-root is required for the container wrapper' >&2
  exit 2
fi

TASK306_GIT_STATUS=$(git -C "$TASK306_REPOSITORY_ROOT" status \
  --porcelain=v1 --untracked-files=all)
if [[ -n "$TASK306_GIT_STATUS" ]]; then
  printf '%s\n' 'formal container generation requires a clean host worktree' >&2
  exit 1
fi
TASK306_PRODUCING_COMMIT=$(git -C "$TASK306_REPOSITORY_ROOT" rev-parse HEAD)
if [[ ! "$TASK306_PRODUCING_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'host HEAD is not a full lowercase commit SHA' >&2
  exit 1
fi
TASK306_CONTAINER_ARGS+=(--producing-commit "$TASK306_PRODUCING_COMMIT")
mkdir -p "$TASK306_OUTPUT_ROOT"
TASK306_OUTPUT_ROOT=$(cd "$TASK306_OUTPUT_ROOT" && pwd -P)

TASK306_DOCKER_MOUNTS=(--volume "$TASK306_REPOSITORY_ROOT:/workspace:ro")
TASK306_DOCKER_MOUNTS+=(--volume "$TASK306_OUTPUT_ROOT:/task306-output")
if [[ $(uname -s) == "Darwin" ]]; then
  TASK306_DOCKER_USER_ARGS=(--user 0:0)
else
  TASK306_DOCKER_USER_ARGS=(--user "$(id -u):$(id -g)")
fi
if [[ -n "$TASK306_REPORT_PATH" ]]; then
  TASK306_REPORT_PARENT=$(dirname "$TASK306_REPORT_PATH")
  TASK306_REPORT_BASENAME=$(basename "$TASK306_REPORT_PATH")
  mkdir -p "$TASK306_REPORT_PARENT"
  TASK306_REPORT_PARENT=$(cd "$TASK306_REPORT_PARENT" && pwd -P)
  TASK306_DOCKER_MOUNTS+=(--volume "$TASK306_REPORT_PARENT:/task306-report")
  if [[ "$TASK306_REPORT_BASENAME" != "report.json" ]]; then
    printf '%s\n' 'container reports must use the filename report.json' >&2
    exit 2
  fi
fi

if ! docker image inspect "$TASK306_IMAGE" >/dev/null 2>&1; then
  if docker buildx version >/dev/null 2>&1; then
    DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
      --tag "$TASK306_IMAGE" "$TASK306_TASK_ROOT"
  else
    DOCKER_BUILDKIT=0 docker build --platform linux/amd64 \
      --tag "$TASK306_IMAGE" "$TASK306_TASK_ROOT"
  fi
fi

docker run --rm --platform linux/amd64 \
  "${TASK306_DOCKER_USER_ARGS[@]}" \
  "${TASK306_DOCKER_MOUNTS[@]}" \
  --workdir "/workspace/$TASK306_RELATIVE_ROOT" \
  --env GIT_OPTIONAL_LOCKS=0 \
  --env GIT_CONFIG_COUNT=1 \
  --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/workspace \
  --env TASK306_CLEAN_CHECKOUT_COMMIT="$TASK306_PRODUCING_COMMIT" \
  "$TASK306_IMAGE" \
  python3 scripts/generate.py --formal "${TASK306_CONTAINER_ARGS[@]}"
