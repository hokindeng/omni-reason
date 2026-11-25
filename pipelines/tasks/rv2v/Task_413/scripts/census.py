#!/usr/bin/env python3
"""Full frozen-release camera-pair census, without conditioning on state."""
import argparse, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py
import imageio_ffmpeg
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import DATASET, SOURCE_REVISION, SUBSETS, FPS, FRAME_COUNT
from src.pipeline.source import iter_sources
from src.pipeline.identity import canonical_digest, hdf5_member_sha256, sha256_file, write_json_create_only
from src.pipeline.geometry import native_size

def video(path):
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(reader)
    reader.close()
    n, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    return {"frames": int(n), "seconds": float(seconds), "fps": float(n)/float(seconds),
            "width": meta["size"][0], "height": meta["size"][1],
            "sha256": sha256_file(path), "bytes": path.stat().st_size}

def build(snapshot):
    sources = list(iter_sources(snapshot))
    identities = {}
    episodes = []
    def ident(path):
        key = path.relative_to(snapshot).as_posix()
        if key not in identities:
            identities[key] = {"path": key, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        return identities[key]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for source in sources:
            problems = []
            hdf = ident(source.hdf5_path)
            with h5py.File(source.hdf5_path, "r") as f:
                member = f[source.hdf5_member]
                length = int(member["actions"].shape[0])
                member_hash = hdf5_member_sha256(member)
                schema = {}
                def record(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        schema[name] = {"shape": list(obj.shape), "dtype": obj.dtype.str}
                member.visititems(record)
            a, e = list(pool.map(video, (source.agent_video, source.eye_video)))
            for path, v, stream in ((source.agent_video, a, 'agentview_rgb'), (source.eye_video, e, 'eye_in_hand_rgb')):
                v["path"] = path.relative_to(snapshot).as_posix()
                identities[v["path"]] = {k:v[k] for k in ("path", "sha256", "bytes")}
                if v["frames"] != length or abs(v["fps"]-FPS) > 0.001:
                    problems.append("camera/HDF5 length or fps mismatch")
                if (v["width"], v["height"]) != native_size(source.subset, stream):
                    problems.append("unexpected publisher dimensions")
            if length != source.manifest_num_samples:
                problems.append("HDF5/manifest length mismatch")
            if length < FRAME_COUNT:
                problems.append("episode shorter than 81")
            episodes.append({"episode_key": source.episode_key, "subset": source.subset,
                "task_id": source.task_id, "aligned_demo": source.aligned_demo,
                "pairing_basis": source.pairing_basis,
                "publisher_demo_id": source.demo_id, "language": source.language,
                "num_frames": length, "hdf5": hdf, "hdf5_member": source.hdf5_member,
                "hdf5_member_sha256": member_hash, "hdf5_schema": schema,
                "streams": {"agentview_rgb": a, "eye_in_hand_rgb": e}, "errors": problems})
            if len(episodes) % 100 == 0:
                print(json.dumps({"censused":len(episodes), "total":len(sources)}), flush=True)
    for subset in SUBSETS:
        ident(snapshot / subset / "manifest.jsonl")
    if (snapshot/"README.md").exists(): ident(snapshot/"README.md")
    return summarize(episodes, sorted(identities.values(), key=lambda r:r['path']))

def summarize(episodes, inventory):
    episodes.sort(key=lambda r:r["episode_key"])
    summary = {}
    for subset in SUBSETS:
        rows = [r for r in episodes if r["subset"] == subset]
        lengths = [r["num_frames"] for r in rows]
        summary[subset] = {"episode_count":len(rows), "length_min":min(lengths), "length_max":max(lengths),
            "length_min_episodes":[r["episode_key"] for r in rows if r["num_frames"]==min(lengths)],
            "length_max_episodes":[r["episode_key"] for r in rows if r["num_frames"]==max(lengths)],
            "nonoverlap_81_window_count":sum(n//FRAME_COUNT for n in lengths)}
    errors = [f"{r['episode_key']}: {err}" for r in episodes for err in r["errors"]]
    if len({r["episode_key"] for r in episodes}) != len(episodes): errors.append("duplicate episode identity")
    if len(episodes)!=4000 or any(s["episode_count"]!=1000 for s in summary.values()):
        errors.append("frozen four-subset episode census differs from 4000")
    result = {"schema_version":"task413-view-source-census/1", "dataset":DATASET,
        "revision":SOURCE_REVISION, "episode_count":len(episodes), "subset_summary":summary,
        "source_files":inventory, "source_file_count":len(inventory),
        "source_total_bytes":sum(r["bytes"] for r in inventory),
        "source_inventory_sha256":canonical_digest(inventory),
        "episode_inventory_sha256":canonical_digest(episodes),
        "episodes":episodes, "errors":errors, "status":"FAIL" if errors else "PASS",
        "pairing_summary":dict(Counter(r['pairing_basis'] for r in episodes)),
        "expected_full_units":{"count":sum(r["num_frames"]//FRAME_COUNT for r in episodes),
          "derivation":"sum floor(publisher episode frame count / 81), across all four official subsets"}}
    result["census_digest"] = canonical_digest(result)
    return result

def revalidate_measurements(snapshot, cache_path, expected_sha):
    """Reuse fresh decoded measurements only after byte identity is reverified.

    A geometry-policy correction need not decode identical 8000 files twice.
    The original failed census is retained and its SHA is bound into the new
    result; no old result or video is edited and no error is silently dropped.
    """
    if sha256_file(cache_path)!=expected_sha: raise ValueError('measurement cache SHA')
    cached=json.loads(cache_path.read_text())
    if cached['revision']!=SOURCE_REVISION or cached['episode_count']!=4000: raise ValueError('measurement cache identity')
    if canonical_digest({k:v for k,v in cached.items() if k!='census_digest'})!=cached['census_digest']: raise ValueError('measurement cache digest')
    if any(e!='unexpected publisher dimensions' for r in cached['episodes'] for e in r['errors']): raise ValueError('unrelated prior measurement error')
    for item in cached['source_files']:
        path=snapshot/item['path']
        if path.stat().st_size!=item['bytes'] or sha256_file(path)!=item['sha256']: raise ValueError('source bytes changed since measurement')
    sources={s.episode_key:s for s in iter_sources(snapshot)}
    if set(sources)!={r['episode_key'] for r in cached['episodes']}: raise ValueError('episode set changed')
    for row in cached['episodes']:
        problems=[]
        source=sources[row['episode_key']]
        row['pairing_basis']=source.pairing_basis
        if source.manifest_num_samples!=row['num_frames']: problems.append('HDF5/manifest length mismatch')
        if source.hdf5_member!=row['hdf5_member'] or source.hdf5_path.relative_to(snapshot).as_posix()!=row['hdf5']['path']:
            raise ValueError('measured HDF5 pairing differs')
        if source.agent_video.relative_to(snapshot).as_posix()!=row['streams']['agentview_rgb']['path'] or source.eye_video.relative_to(snapshot).as_posix()!=row['streams']['eye_in_hand_rgb']['path']:
            raise ValueError('measured RGB pairing differs')
        for stream,v in row['streams'].items():
            if v['frames']!=row['num_frames'] or abs(v['fps']-FPS)>0.001: problems.append('camera/HDF5 length or fps mismatch')
            if (v['width'],v['height'])!=native_size(row['subset'],stream): problems.append('unexpected publisher dimensions')
        if row['num_frames']<FRAME_COUNT: problems.append('episode shorter than 81')
        row['errors']=problems
    result=summarize(cached['episodes'],cached['source_files'])
    result['measurement_provenance']={'method':'complete local-byte SHA revalidation of this runs fresh decoded census',
        'measurement_census_sha256':expected_sha,'measurement_census_digest':cached['census_digest'],
        'superseded_failure':'incorrect all-streams-512 assumption; native soft-subset external streams are 1024px',
        'verified_source_file_count':len(cached['source_files'])}
    result['census_digest']=canonical_digest({k:v for k,v in result.items() if k!='census_digest'})
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reuse-measurements",type=Path)
    p.add_argument("--measurements-sha256")
    a=p.parse_args()
    if bool(a.reuse_measurements)!=bool(a.measurements_sha256): p.error('both measurement cache arguments required')
    result=revalidate_measurements(a.snapshot_root,a.reuse_measurements,a.measurements_sha256) if a.reuse_measurements else build(a.snapshot_root)
    write_json_create_only(a.output,result)
    print(json.dumps({k:result[k] for k in ("status","episode_count","census_digest","expected_full_units")}))
    sys.exit(0 if result["status"]=="PASS" else 1)
