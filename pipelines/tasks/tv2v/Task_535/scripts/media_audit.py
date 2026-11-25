#!/usr/bin/env python3
"""Full read-only OpenCV audit for downloaded STSVD source pairs."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import cv2

def inspect(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = bool(cap.isOpened())
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    decoded = 0
    if opened:
        while True:
            ok, _ = cap.read()
            if not ok: break
            decoded += 1
        cap.release()
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return {"path": str(path), "bytes": path.stat().st_size if path.is_file() else 0,
            "sha256": digest, "opened": opened, "declared_frames": declared,
            "decoded_frames": decoded, "width": width, "height": height, "fps": fps}

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(); rows=[]; failures=[]
    for i in range(1,121):
        smoke=inspect(a.root/f"with_smoke{i}.mp4"); clean=inspect(a.root/f"without_smoke{i}.mp4")
        pair={"sequence_id": str(i), "smoky": smoke, "clean": clean}
        pair["valid"] = all(x["opened"] and x["decoded_frames"]==100 and x["declared_frames"]==100 and (x["width"],x["height"])==(1080,720) and abs(x["fps"]-25)<1e-3 for x in (smoke,clean)) and smoke["decoded_frames"]==clean["decoded_frames"]
        if not pair["valid"]: failures.append(pair)
        rows.append(pair)
    payload={"schema_version":"task535-media-audit/1","sequence_count":len(rows),"valid_pair_count":len(rows)-len(failures),"failure_count":len(failures),"pairs":rows}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:payload[k] for k in ('sequence_count','valid_pair_count','failure_count')})); return 0 if not failures else 1
if __name__ == '__main__': raise SystemExit(main())
