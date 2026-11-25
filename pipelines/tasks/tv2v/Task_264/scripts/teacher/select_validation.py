#!/usr/bin/env python3
import collections, hashlib, json
from pathlib import Path
ROOT = Path("/data/task261/scale-canary-v1")
INV = ROOT / "source-inventory"
PREFIX = "raw/taxonomy/Task_12_object_motion_future_frame_prediction/DROID_720p_subset/"
objects = json.loads((INV / "shared-s3-objects.json").read_text())
cal = json.loads((INV / "cam2base_extrinsics.json").read_text())
serials = json.loads((INV / "camera_serials.json").read_text())
intr = json.loads((INV / "intrinsics.json").read_text())
keep_raw = json.loads((INV / "keep_ranges_1_0_1.json").read_text())
langs = json.loads((INV / "droid_language_annotations.json").read_text())
keep_by_rel = {}
for key, ranges in keep_raw.items():
    marker = "/r2d2-data-full/"
    if marker not in key or "/recordings/MP4--" not in key:
        continue
    rel = key.split(marker, 1)[1].split("/recordings/MP4--", 1)[0]
    keep_by_rel[rel] = ranges
groups = collections.defaultdict(list)
for obj in objects:
    key = obj["Key"]
    relkey = key[len(PREFIX):] if key.startswith(PREFIX) else key
    episode_dir = relkey.split("/recordings/MP4/", 1)[0] if "/recordings/MP4/" in relkey else relkey.rsplit("/", 1)[0]
    groups[episode_dir].append(obj)
reviewed = set()
v30 = Path("/data/task261/mask-qc-v1/validation30.json")
if v30.exists():
    reviewed = {x["episode_id"] for x in json.loads(v30.read_text())["episodes"]}
candidates = []
rejects = collections.Counter()
for rel, items in groups.items():
    by_name = {x["Key"].rsplit("/", 1)[-1]: x for x in items}
    meta = next((x for x in items if "/metadata_" in x["Key"]), None)
    traj = next((x for x in items if x["Key"].endswith("/trajectory.h5")), None)
    if meta is None or traj is None:
        rejects["missing_metadata_or_trajectory"] += 1; continue
    eid = meta["Key"].rsplit("/metadata_", 1)[1][:-5]
    if eid in reviewed:
        rejects["reviewed_validation30"] += 1; continue
    if eid not in cal or eid not in serials or eid not in intr:
        rejects["missing_calibration"] += 1; continue
    if rel not in keep_by_rel:
        rejects["missing_keep_range"] += 1; continue
    ranges = keep_by_rel[rel]
    frames = sum(int(b)-int(a) for a,b in ranges)
    if not 48 <= frames <= 900:
        rejects["duration_outside_48_900"] += 1; continue
    c = cal[eid]
    quality = float(c.get("quality_metric", 0.0))
    if quality < 0.75:
        rejects["calibration_below_0_75"] += 1; continue
    cams = serials[eid]
    allowed = {str(cams.get("ext1_cam_serial")): "ext1", str(cams.get("ext2_cam_serial")): "ext2"}
    calibrated = [(str(k), allowed[str(k)]) for k in c if str(k) in allowed]
    calibrated = [(s, role) for s, role in calibrated if s in intr[eid] and s+".mp4" in by_name]
    if not calibrated:
        rejects["no_calibrated_external_video"] += 1; continue
    serial, role = sorted(calibrated, key=lambda x: x[1])[0]
    camera_intrinsics = intr[eid][serial]
    fx, _cx, fy, _cy = camera_intrinsics["cameraMatrix"]
    if (
        int(camera_intrinsics.get("width", 0)) != 1280
        or int(camera_intrinsics.get("height", 0)) != 720
        or float(fx) <= 0
        or float(fy) <= 0
    ):
        rejects["invalid_external_camera_intrinsics"] += 1; continue
    candidates.append({
        "episode_id": eid, "lab": eid.split("+",1)[0], "relative_path": rel,
        "camera_serial": serial, "camera_role": role, "keep_ranges": ranges, "frames": frames,
        "calibration_source": c.get("source"), "calibration_metric_type": c.get("metric_type"),
        "calibration_quality_metric": quality, "cam2base_extrinsics_xyz_rpy": c[serial],
        "intrinsics": camera_intrinsics, "language_annotations": langs.get(eid),
        "source_objects": {"metadata": meta, "video": by_name[serial+".mp4"], "trajectory": traj},
    })
by_lab = collections.defaultdict(list)
for x in candidates:
    score = hashlib.sha256(("task261-scale-canary-v1|"+x["episode_id"]+"|"+x["camera_serial"]).encode()).hexdigest()
    by_lab[x["lab"]].append((score, x))
for lab in by_lab: by_lab[lab].sort()
lab_order = sorted(by_lab, key=lambda lab: hashlib.sha256(("lab|"+lab).encode()).hexdigest())
selected = []; roles = collections.Counter()
for lab in lab_order:
    options = [x for _,x in by_lab[lab]]
    options.sort(key=lambda x: (roles[x["camera_role"]], hashlib.sha256(x["episode_id"].encode()).hexdigest()))
    chosen = options[0]; chosen["selection_index"] = len(selected); selected.append(chosen); roles[chosen["camera_role"]] += 1
    if len(selected) == 10: break
if len(selected) < 10: raise SystemExit(f"only selected {len(selected)}")
manifest = {
    "schema_version": "task261-scale-canary-v1", "state": "selected_not_processed",
    "source": {"bucket": "__OMNI_TV2V_BUCKET__", "prefix": PREFIX, "objects": len(objects),
      "bytes": sum(x["Size"] for x in objects),
      "inventory_sha256": hashlib.sha256((INV/"shared-s3-objects.json").read_bytes()).hexdigest(),
      "annotation_revision": "bcb840c3b496533e0adf548a54b51f2f00057837"},
    "policy": {"unseen_from_validation30": True, "complete_metadata_video_trajectory": True,
      "external_camera_only": True, "calibration_quality_min": 0.75, "kept_frames_range": [48,900],
      "distinct_labs": True, "selection": "deterministic hash, one episode per lab, role-balanced",
      "per_video_parameter_tuning": False},
    "candidate_count": len(candidates),
    "candidate_count_by_lab": dict(sorted((k,len(v)) for k,v in by_lab.items())),
    "rejected_counts": dict(rejects), "episodes": selected}
(ROOT/"selection.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
summary = {"candidate_count": len(candidates), "selected_count": len(selected),
  "labs": [x["lab"] for x in selected], "camera_roles": dict(roles),
  "frames": sum(x["frames"] for x in selected),
  "selection_sha256": hashlib.sha256((ROOT/"selection.json").read_bytes()).hexdigest()}
(ROOT/"selection-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
print(json.dumps(summary, indent=2))
