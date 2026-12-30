#!/usr/bin/env bash
# Run the training CLI in the documented Neuron environment.
set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 2 ]]; then
  echo "Usage: bash training/neuron.sh /absolute/work-directory <training command> [arguments]" >&2
  exit 2
fi
work_dir=$1
shift
mkdir -p "$work_dir"
work_dir=$(cd "$work_dir" && pwd)
devices=()
for device in /dev/neuron[0-9]*; do
  [[ -c "$device" ]] && devices+=(--device "$device")
done
if [[ ${#devices[@]} -eq 0 ]]; then
  echo "No Trainium devices found. Run this command on the Trainium host." >&2
  exit 2
fi
# Training runs one process per logical core; encoding is a single CPU process.
threads=1
if [[ $1 == encode ]]; then
  threads=$(( ($(nproc) + 1) / 2 ))
fi
exec docker run --rm --init --ipc=host --network=host --ulimit memlock=-1 \
  "${devices[@]}" --user "$(id -u):$(id -g)" \
  -e HOME=/work -e OMP_NUM_THREADS="$threads" -e MKL_NUM_THREADS="$threads" \
  -e NEURON_LOGICAL_NC_CONFIG=2 -e TORCH_NEURONX_NEFF_CACHE_DIR=/work/neuron-cache \
  -v "$repo_dir:/workspace:ro" -v "$work_dir:/work" \
  omni-reason-training python training/run.py "$@"
