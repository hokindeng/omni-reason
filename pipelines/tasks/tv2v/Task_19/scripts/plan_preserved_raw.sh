#!/usr/bin/env bash
# Run the approved Task 19 media/partition filter without encoding samples.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <video_and_anns.tar.gz> <new-work-root>" >&2
  exit 2
fi

archive_path=$1
work_root=$2
source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
raw_root="$work_root/raw"
results_root="$work_root/results"
summary_path="$results_root/task19-plan-summary.json"

[[ -f "$archive_path" ]] || { echo "missing archive: $archive_path" >&2; exit 2; }
[[ -d "$work_root" ]] || { echo "missing work root: $work_root" >&2; exit 2; }
[[ ! -e "$summary_path" ]] || {
  echo "refusing to overwrite summary: $summary_path" >&2
  exit 2
}

mkdir -p "$raw_root" "$results_root"

# Stream the two inner tars directly from the preserved outer archive. This
# avoids creating a second 45 GiB copy of video.tar.gz on the worker.
tar -xOzf "$archive_path" oops_dataset/annotations.tar.gz | tar -xzf - -C "$raw_root"
tar -xOzf "$archive_path" oops_dataset/video.tar.gz | tar -xzf - -C "$raw_root"

primary_manifest=$(find "$raw_root" -type f -name transition_times.json -print -quit)
heldout_manifest=$(find "$raw_root" -type f -name heldout_transition_times.json -print -quit)
filtered_list=$(find "$raw_root" -type f -name filtered_vids.txt -print -quit)
[[ -n "$primary_manifest" ]] || { echo "transition_times.json was not extracted" >&2; exit 2; }
[[ -n "$heldout_manifest" ]] || { echo "heldout_transition_times.json was not extracted" >&2; exit 2; }
[[ -n "$filtered_list" ]] || { echo "filtered_vids.txt was not extracted" >&2; exit 2; }

python3 "$source_root/scripts/generate.py" \
  --raw-root "$raw_root" \
  --manifest "$primary_manifest" \
  --manifest "$heldout_manifest" \
  --filtered-list "$filtered_list" \
  --max-before-seconds 5 \
  --max-after-seconds 5 \
  --min-segment-seconds 1 \
  --output-fps 16 \
  --boundary-gap-seconds 0 \
  --output-root "$results_root/no-sample-output" \
  --summary-path "$summary_path" \
  --plan-only
