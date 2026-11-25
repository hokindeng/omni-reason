#!/usr/bin/env bash
# Execute a fixed Model image on chips explicitly assigned to this process.
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo 'Usage: bash model/neuron.sh /absolute/work-directory chip-ids [model arguments]' >&2
  exit 2
fi
work_dir=$1
chips=$2
shift 2
mkdir -p "$work_dir"
work_dir=$(cd "$work_dir" && pwd)
lock_dir="${OMNI_NEURON_LOCK_DIR:-/tmp/omni-neuron-$(id -u)}"
mkdir -p "$lock_dir"
authentication=()
if [[ -n "${OMNI_NEURON_HF_TOKEN_FILE:-}" ]]; then
  python3 - "$OMNI_NEURON_HF_TOKEN_FILE" <<'PY'
import os,stat,sys
p=sys.argv[1];s=os.stat(p)
if not os.path.isabs(p) or not stat.S_ISREG(s.st_mode) or s.st_mode & 0o077:
    raise SystemExit('HF token file must be an absolute private regular file')
PY
  authentication=(-v "$OMNI_NEURON_HF_TOKEN_FILE:/run/hf-token:ro" -e HF_TOKEN_PATH=/run/hf-token)
fi
devices=()
# Neuron discovery requires the physical device descriptors, including on high
# offset partitions. Actual allocation is restricted to the requested core range
# by the Model process, and cooperative leases share this host lock directory.
for device in /dev/neuron[0-9]*; do
  [[ -c "$device" ]] && devices+=(--device "$device")
done
if [[ ${#devices[@]} -eq 0 ]]; then
  echo 'No Trainium devices found; use a Linux Trainium2 host.' >&2
  exit 2
fi
exec docker run --init --ipc=host --network=host --ulimit memlock=-1 \
  --user "$(id -u):$(id -g)" "${devices[@]}" "${authentication[@]}" \
  -e HOME=/work -e OMNI_NEURON_LOCK_DIR=/run/omni-neuron-locks \
  -v "$lock_dir:/run/omni-neuron-locks" -v "$work_dir:/work" \
  "${OMNI_NEURON_IMAGE:-omni-reason-neuron:1.0.0}" "$@" \
  --chip-ids "$chips" --assets /work/model-assets --cache-dir /work/neuron-cache

