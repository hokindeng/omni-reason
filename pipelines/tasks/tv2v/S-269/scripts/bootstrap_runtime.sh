#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <runtime-directory>" >&2
  exit 2
fi

runtime_dir=$1
task_root=$(cd "$(dirname "$0")/.." && pwd)
calvin_env_dir="$runtime_dir/calvin_env"
venv_dir="$runtime_dir/venv"
calvin_env_commit=797142c588c21e76717268b7b430958dbd13bf48

if [[ -e "$runtime_dir" ]]; then
  echo "refusing to reuse existing runtime directory: $runtime_dir" >&2
  exit 1
fi

mkdir -p "$runtime_dir"
git clone --filter=blob:none --no-checkout \
  https://github.com/mees/calvin_env.git "$calvin_env_dir"
git -C "$calvin_env_dir" checkout --detach "$calvin_env_commit"

uv venv --python 3.10 "$venv_dir"
uv pip install --python "$venv_dir/bin/python" -r "$task_root/requirements.txt"
uv pip install --python "$venv_dir/bin/python" --no-deps --editable "$calvin_env_dir"

observed=$(git -C "$calvin_env_dir" rev-parse HEAD)
if [[ "$observed" != "$calvin_env_commit" ]]; then
  echo "CALVIN environment commit mismatch: $observed" >&2
  exit 1
fi

echo "runtime ready: $venv_dir/bin/python"
