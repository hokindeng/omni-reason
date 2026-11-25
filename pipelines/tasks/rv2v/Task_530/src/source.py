"""Official CTC lineage and pinned local source decoding; no pseudo-labels."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .config import ROOT, RADIUS, COLOR
from core.io import digest

class Sequence:
    def __init__(self, seq, cache, ledger):
        self.seq, self.cache = seq, Path(cache)
        self.records = {r["uri"].removeprefix("s3://__OMNI_TV2V_BUCKET__/"): r for r in ledger["sources"]}
        text = self.read(ROOT + f"{seq}_GT/TRA/man_track.txt").decode("utf-8-sig")
        self.tracks, self.children = parse_tracks(text)
        self.frames = {}

    def read(self, key):
        record = self.records[key]
        if record["version_id"] in (None, "", "null"):
            raise ValueError("Missing source VersionId")
        path = self.cache / (hashlib.sha256(key.encode()).hexdigest() + ".bin")
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError("Source bytes do not match frozen ledger: " + key)
        return path.read_bytes()

    def frame(self, t):
        if t not in self.frames:
            keys = [ROOT + f"{self.seq}/t{t:03d}.tif", ROOT + f"{self.seq}_GT/TRA/man_track{t:03d}.tif"]
            raw, labels = [cv2.imdecode(np.frombuffer(self.read(k), np.uint8), -1) for k in keys]
            assert raw is not None and labels is not None
            assert raw.shape == labels.shape == (700, 1100) and raw.dtype == np.uint16
            actual = set(map(int, np.unique(labels))) - {0}
            expected = {i for i, (b, e, _) in self.tracks.items() if b <= t <= e}
            assert actual == expected, "Full label/track lifespan disagreement"
            counts = np.bincount(labels.ravel())
            yy, xx = np.indices(labels.shape)
            sx = np.bincount(labels.ravel(), weights=xx.ravel())
            sy = np.bincount(labels.ravel(), weights=yy.ravel())
            centers = {i: (float(sx[i] / counts[i]), float(sy[i] / counts[i])) for i in actual}
            self.frames[t] = raw, labels, centers
        return self.frames[t]

def parse_tracks(text):
    tracks, children = {}, defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        i, b, e, p = map(int, line.split())
        if i in tracks or i <= 0 or b < 0 or e < b or p == i:
            raise ValueError("Invalid lineage row")
        tracks[i] = (b, e, p)
        if p:
            children[p].append(i)
    for i in tracks:
        visited, cur = set(), i
        while cur:
            if cur not in tracks or cur in visited:
                raise ValueError("Orphan or cyclic ancestry")
            visited.add(cur)
            cur = tracks[cur][2]
    return tracks, children

def family_of(root, children):
    result, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i in result:
            raise ValueError("Cyclic lineage")
        result.add(i)
        stack.extend(children.get(i, []))
    return result

def gray_image(raw, contrast):
    lo, hi = contrast
    return np.clip((raw.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)

def inspect(seq, root, start, end):
    tracks, children = seq.tracks, seq.children
    assert tracks[root][0] <= start <= tracks[root][1] < end
    family = family_of(root, children)
    for i in family:
        b, e, _ = tracks[i]
        if b <= end and e < end:
            ds = children.get(i, [])
            assert len(ds) == 2 and all(tracks[d][0] == e + 1 for d in ds), "Incomplete visible branch"
    frames = [seq.frame(t) for t in range(start, end + 1)]
    # One exact, fixed global percentile transform over the complete clip.
    contrast = list(map(float, np.percentile(np.stack([f[0] for f in frames]), (0.5, 99.5))))
    assert contrast[1] > contrast[0]
    records, visible, separations = [], [], []
    for t, (raw, labels, centers) in zip(range(start, end + 1), frames):
        active = sorted(i for i in family if tracks[i][0] <= t <= tracks[i][1])
        assert active and (t != start or active == [root])
        gray = gray_image(raw, contrast)
        marks = []
        for i in active:
            x, y = centers[i]
            assert RADIUS + 2 <= x < raw.shape[1] - RADIUS - 2
            assert RADIUS + 2 <= y < raw.shape[0] - RADIUS - 2
            median = float(np.median(gray[labels == i]))
            other_dist = min((float(np.hypot(x - px, y - py)) for j, (px, py) in centers.items()
                              if j not in family), default=float(raw.shape[1]))
            marks.append({"track_id": i, "x": x, "y": y, "marker_median_gray": median,
                          "nearest_unrelated_centroid_distance": other_dist})
            visible.append(median)
            separations.append(other_dist)
        records.append({"source_frame": t, "active_ids": active, "marks": marks,
                        "all_visible_cells": len(centers)})
    return {"sequence": seq.seq, "mother_id": root, "source_start": start, "source_end": end,
            "frame_count": end - start + 1, "contrast_low_high": contrast, "frames": records,
            "visibility_min": float(min(visible)), "visibility_p10": float(np.percentile(visible, 10)),
            "nearest_unrelated_centroid_min": float(min(separations)),
            "first_frame_unrelated_distance": records[0]["marks"][0]["nearest_unrelated_centroid_distance"]}

def marked(gray, marks):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for m in marks:
        cv2.circle(out, (round(m["x"]), round(m["y"])), RADIUS, COLOR, 2, cv2.LINE_AA)
    return out
