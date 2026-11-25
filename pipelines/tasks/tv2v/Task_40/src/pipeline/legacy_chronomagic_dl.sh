#!/bin/bash
export PATH=/usr/local/bin:$PATH:~/.local/bin
TAX=s3://__OMNI_TV2V_BUCKET__/raw/taxonomy; cd ~/b6; LOG=~/dl_logs/cm_flower.log
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
rm -rf chronomagic
log "list repo files"
python3 - <<'PY' | tee -a "$LOG"
from huggingface_hub import list_repo_files
fs=list_repo_files("BestWishYsh/ChronoMagic",repo_type="dataset")
print("TOTAL_FILES",len(fs))
import collections
ext=collections.Counter(f.split(".")[-1] for f in fs if "." in f)
print("EXT",dict(ext))
for f in fs[:8]: print("F",f)
PY
log "snapshot_download"
python3 - <<'PY' >> ~/dl_logs/cm_flower_dl.log 2>&1
from huggingface_hub import snapshot_download
snapshot_download("BestWishYsh/ChronoMagic",repo_type="dataset",local_dir="chronomagic",max_workers=8)
PY
log "unzip video/video.zip"
mkdir -p chronomagic/video_mp4
unzip -oq chronomagic/video/video.zip -d chronomagic/video_mp4 >> ~/dl_logs/cm_flower_dl.log 2>&1
rm -f chronomagic/video/video.zip
nv=$(find chronomagic/video_mp4 -iname '*.mp4' | wc -l)
log "ChronoMagic mp4=$nv size=$(du -sh chronomagic 2>/dev/null|cut -f1)"
find chronomagic/video_mp4 -iname '*.mp4' | head -3 | while read f; do cp "$f" ~/b6_samples/; done
cp chronomagic/caption/*.csv ~/b6_meta/ 2>/dev/null
aws s3 cp chronomagic "$TAX/plant_flowering_timelapse_prediction/ChronoMagic/" --recursive --only-show-errors && log "SYNCED ChronoMagic"
echo "$nv" > ~/b6_meta/chronomagic_count.txt
rm -rf chronomagic
log "CHRONOMAGIC DONE"
