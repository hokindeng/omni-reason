#!/usr/bin/env bash
set -euo pipefail

# Sample-archive helper for local smoke reproducibility. The complete Task_471
# Raw prefix also contains the official small and full archives recorded in
# DATA_MANIFEST.md.
BUCKET="${BUCKET:-__OMNI_TV2V_BUCKET__}"
PREFIX="${PREFIX:-raw/taxonomy/Task_471_moving_cable_motion_segmentation_data-pipeline/archives}"
URL="${URL:-https://data.ciirc.cvut.cz/public/projects/2024MovingCables/MovingCables_sample.tar}"
KEY="${KEY:-$PREFIX/MovingCables_sample.tar}"
EXPECTED_SIZE="${EXPECTED_SIZE:-84633600}"
EXPECTED_SHA256="${EXPECTED_SHA256:-b0d5fcff8eed3d380f9bb812c0e0ffe7ab25a03e82cfbad6120e46b2552dc45a}"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
archive="$tmp/MovingCables_sample.tar"

existing="$(aws s3api head-object --bucket "$BUCKET" --key "$KEY" --query ContentLength --output text 2>/dev/null || true)"
if [[ "$existing" == "$EXPECTED_SIZE" ]]; then
  echo "SKIP existing same-size s3://$BUCKET/$KEY"
  exit 0
fi
if [[ -n "$existing" && "$existing" != "None" ]]; then
  echo "ERROR refusing to overwrite existing object with unexpected size: s3://$BUCKET/$KEY size=$existing" >&2
  exit 2
fi

curl -L --fail --retry 30 --retry-delay 15 --connect-timeout 60 "$URL" -o "$archive"
actual_sha="$(sha256sum "$archive" | awk '{print $1}')"
actual_size="$(stat -c '%s' "$archive")"
if [[ "$actual_size" != "$EXPECTED_SIZE" || "$actual_sha" != "$EXPECTED_SHA256" ]]; then
  echo "ERROR archive verification failed size=$actual_size sha256=$actual_sha" >&2
  exit 3
fi

aws s3 cp "$archive" "s3://$BUCKET/$KEY" --only-show-errors --sse AES256
aws s3api put-object-tagging \
  --bucket "$BUCKET" \
  --key "$KEY" \
  --tagging 'TagSet=[{Key=Task,Value=Task_471},{Key=Dataset,Value=MovingCables},{Key=Source,Value=official-sample}]' \
  >/dev/null
echo "DONE s3://$BUCKET/$KEY"
