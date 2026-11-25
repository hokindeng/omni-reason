#!/bin/bash
# Autonomous-driving taxonomy corpus: download -> extract -> sync to S3 -> stash samples -> free disk.
# Runs on the us-east-2 box (ubuntu). One dataset at a time to respect disk.
set -u
export PATH=/usr/local/bin:$PATH
S3=s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_6_autonomous_driving_object_recognition_data-pipeline
D=~/data; SAMP=~/samples; LOG=~/dl_logs/driver.log
mkdir -p "$D" "$SAMP" ~/dl_logs
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
gb(){ du -sh "$1" 2>/dev/null | cut -f1; }

sync_ds(){ # $1 = local dir, $2 = dataset name under taxonomy
  log "SYNC $2  ($(gb "$1")) -> $S3/$2/"
  aws s3 cp "$1" "$S3/$2/" --recursive --only-show-errors && log "SYNCED $2" || log "SYNC FAIL $2"
}
stash(){ # copy up to N sample files matching a find into samples/<name>
  local src="$1" name="$2" n="${3:-120}"
  mkdir -p "$SAMP/$name"
  # try to grab RGB + label sample frames; caller passes a directory, we sample images
  find "$src" -type f \( -iname '*.png' -o -iname '*.jpg' \) 2>/dev/null | head -400 > /tmp/flist_$name
  head -$n /tmp/flist_$name | while read f; do
    rel=$(echo "$f" | sed "s#$src/##; s#/#__#g"); cp "$f" "$SAMP/$name/$rel" 2>/dev/null
  done
  log "STASHED $(ls "$SAMP/$name" | wc -l) sample files for $name"
}

########## 1. SYNTHIA RAND-CITYSCAPES (already downloading via aria2) ##########
log "=== SYNTHIA_RAND_CITYSCAPES ==="
cd "$D/synthia"
while [ -f SYNTHIA_RAND_CITYSCAPES.rar.aria2 ]; do sleep 20; done
log "RAND rar ready ($(gb SYNTHIA_RAND_CITYSCAPES.rar))"
mkdir -p rand && (cd rand && 7z x -y ../SYNTHIA_RAND_CITYSCAPES.rar >/dev/null 2>&1 || unrar x -o+ ../SYNTHIA_RAND_CITYSCAPES.rar >/dev/null 2>&1)
stash "$D/synthia/rand" SYNTHIA_RAND_CITYSCAPES 60
sync_ds "$D/synthia/rand" SYNTHIA_RAND_CITYSCAPES
rm -rf "$D/synthia/rand" "$D/synthia/SYNTHIA_RAND_CITYSCAPES.rar"*

########## 2. SYNTHIA VIDEO SEQS x4 ##########
for SEQ in SYNTHIA-SEQS-01-DAWN SYNTHIA-SEQS-02-SUMMER SYNTHIA-SEQS-04-NIGHT SYNTHIA-SEQS-05-RAIN; do
  log "=== $SEQ ==="
  cd "$D/synthia"
  aria2c -x8 -s8 -c --auto-file-renaming=false -o "$SEQ.rar" \
    "http://synthia-dataset.cvc.uab.cat/SYNTHIA_SEQS/$SEQ.rar" >> ~/dl_logs/${SEQ}.log 2>&1
  [ -f "$SEQ.rar" ] || { log "DL FAIL $SEQ"; continue; }
  mkdir -p "seq_$SEQ" && (cd "seq_$SEQ" && 7z x -y "../$SEQ.rar" >/dev/null 2>&1 || unrar x -o+ "../$SEQ.rar" >/dev/null 2>&1)
  stash "$D/synthia/seq_$SEQ" "$SEQ" 90
  sync_ds "$D/synthia/seq_$SEQ" "SYNTHIA_SEQS/$SEQ"
  rm -rf "$D/synthia/seq_$SEQ" "$D/synthia/$SEQ.rar"*
done

########## 3. CamVid (real video, all 4 classes) ##########
log "=== CamVid ==="
mkdir -p "$D/camvid"; cd "$D/camvid"
aria2c -x4 -c -o 701_StillsRaw_full.zip "http://web4.cs.ucl.ac.uk/staff/g.brostow/MotionSegRecData/files/701_StillsRaw_full.zip" >> ~/dl_logs/camvid.log 2>&1
aria2c -x4 -c -o LabeledApproved_full.zip "http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/data/LabeledApproved_full.zip" >> ~/dl_logs/camvid.log 2>&1
mkdir -p ex && cd ex && unzip -oq ../701_StillsRaw_full.zip 2>/dev/null; unzip -oq ../LabeledApproved_full.zip 2>/dev/null; cd ..
stash "$D/camvid/ex" CamVid 120
sync_ds "$D/camvid/ex" CamVid
rm -rf "$D/camvid"

########## 4. KITTI semantic segmentation ##########
log "=== KITTI_semantic ==="
mkdir -p "$D/kitti"; cd "$D/kitti"
aria2c -x4 -c -o data_semantics.zip "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_semantics.zip" >> ~/dl_logs/kitti.log 2>&1
mkdir -p ex && cd ex && unzip -oq ../data_semantics.zip 2>/dev/null; cd ..
stash "$D/kitti/ex" KITTI_semantic 120
sync_ds "$D/kitti/ex" KITTI_semantic
rm -rf "$D/kitti"

########## 5. A2D2 semantic (real, all 4, commercial-usable) — largest, last ##########
log "=== A2D2_camera_lidar_semantic (176GB) ==="
mkdir -p "$D/a2d2"; cd "$D/a2d2"
aws s3 cp --no-sign-request --region eu-central-1 s3://aev-autonomous-driving-dataset/camera_lidar_semantic.tar ./camera_lidar_semantic.tar --only-show-errors >> ~/dl_logs/a2d2.log 2>&1
log "A2D2 tar downloaded ($(gb camera_lidar_semantic.tar))"
mkdir -p ex && tar -xf camera_lidar_semantic.tar -C ex >> ~/dl_logs/a2d2.log 2>&1
stash "$D/a2d2/ex" A2D2_camera_lidar_semantic 150
sync_ds "$D/a2d2/ex" A2D2_camera_lidar_semantic
rm -rf "$D/a2d2"

log "=== ALL DONE ==="
aws s3 ls "$S3/" 2>&1 | tee -a "$LOG"
