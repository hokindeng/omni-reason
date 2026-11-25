"""Metadata-only VPData census. This never admits or generates media."""
import argparse
import collections
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

REVISION = "04365cc49f9b03211ade1a2fc83309a2b7fe9907"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Refusing to replace differing artifact: {path}")
    else:
        path.write_text(data)


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    sources = {}
    url_paths = collections.defaultdict(list)
    with (source / "videovo.csv").open() as stream:
        reader = csv.DictReader(stream)
        source_fields = reader.fieldnames
        for row in reader:
            key = Path(row["file_path"]).name
            if key in sources:
                raise ValueError(f"Ambiguous source basename {key}")
            sources[key] = row
            url_paths[row["video_url"]].append(key)
    splits = {}
    counts = {}
    for split in ("train", "val", "test"):
        rows = []
        all_rows = 0
        with (source / f"pexels_videovo_{split}_dataset.csv").open() as stream:
            for row_number, row in enumerate(csv.DictReader(stream), 2):
                all_rows += 1
                if not row["path"].endswith(".0.mp4"):
                    continue
                if row["path"] not in sources:
                    raise ValueError(f"Unmatched Videvo source {row['path']}")
                start, end, mask = (int(row[k]) for k in ("start_frame", "end_frame", "mask_id"))
                fps = Fraction(row["fps"])
                if start < 0 or end <= start or fps <= 0 or mask <= 0:
                    raise ValueError(f"Invalid annotation {split}:{row_number}")
                rows.append({"path": row["path"], "start_frame": start,
                             "end_frame_exclusive": end, "fps": str(fps), "mask_id": mask,
                             "csv_row": row_number, "caption_sha256": hashlib.sha256(row["caption"].encode()).hexdigest()})
        splits[split] = rows
        frames = [r["end_frame_exclusive"] - r["start_frame"] for r in rows]
        seconds = [float(Fraction(n) / Fraction(r["fps"])) for n, r in zip(frames, rows)]
        counts[split] = {"annotation_rows": len(rows), "all_source_rows": all_rows,
                         "mother_videos": len({r["path"] for r in rows}),
                         "unique_segments": len({(r["path"], r["start_frame"], r["end_frame_exclusive"]) for r in rows}),
                         "metadata_min_frames": min(frames), "metadata_min_seconds": min(seconds),
                         "metadata_mean_seconds": sum(seconds) / len(seconds)}
    held_paths = {r["path"] for s in ("val", "test") for r in splits[s]}
    held_urls = {sources[p]["video_url"] for p in held_paths}
    groups = collections.defaultdict(list)
    for row in splits["train"]:
        groups[row["path"]].append(row)
    duplicate_urls = {u: sorted(ps) for u, ps in url_paths.items() if len(ps) > 1}
    records = []
    for i, (path, candidates) in enumerate(sorted(groups.items()), 1):
        candidates.sort(key=lambda r: (-Fraction(r["end_frame_exclusive"] - r["start_frame"], 1) / Fraction(r["fps"]),
                                      r["start_frame"], r["end_frame_exclusive"], r["mask_id"], r["csv_row"]))
        src = sources[path]
        reasons = ["asset_rights_unverified", "paired_decode_pending", "cross_task_content_dedup_pending"]
        if path in held_paths or src["video_url"] in held_urls:
            reasons.append("held_out_source_overlap")
        if src["video_url"] in duplicate_urls:
            reasons.append("duplicate_source_url_requires_resolution")
        records.append({"mother_id": path.split(".")[0], "candidate_output_ordinal": i,
                        "raw_member_suffix": src["file_path"],
                        "mask_member_suffix": path.split(".")[0] + "/all_masks.npz",
                        "source_url": src["video_url"], "source_revision": REVISION,
                        "status": "not_admitted", "pending_reasons": reasons,
                        "ranked_annotations": candidates})
    path = output / "ranked-mothers.jsonl"
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    if path.exists() and path.read_text() != data:
        raise ValueError("Existing census differs; use a new output directory")
    if not path.exists():
        path.write_text(data)
    info = json.loads((source / "repo-info.json").read_text())
    inventories = {}
    for prefix in ("videovo_raw_videos/", "videovo_masks/"):
        entries = sorted((x for x in info["siblings"] if x["rfilename"].startswith(prefix) and x["rfilename"].endswith(".zip")), key=lambda x: x["rfilename"])
        inventories[prefix] = {"count": len(entries), "bytes": sum(x["size"] for x in entries)}
        write_json(output / (prefix.rstrip("/") + "-archives.json"), entries)
    summary = {"task_id": "Task_579", "revision": REVISION, "source_fields": source_fields,
               "source_rows": len(sources), "duplicate_source_urls": duplicate_urls,
               "splits": counts, "ranked_mother_count": len(records), "admitted_count": 0,
               "candidate_policy": "Longest duration first, then start/end/mask_id/CSV row. Select first passing complete QC only after admission.",
               "interval": "[start_frame,end_frame), per publisher training and evaluation code",
               "held_out_overlap_mothers": sum("held_out_source_overlap" in r["pending_reasons"] for r in records),
               "duplicate_url_flagged_train_mothers": sum("duplicate_source_url_requires_resolution" in r["pending_reasons"] for r in records),
               "inventory": inventories, "media_decoded": False,
               "source_hashes": {p.name: digest(p) for p in sorted(source.iterdir()) if p.is_file()},
               "ranked_manifest_sha256": digest(path)}
    write_json(output / "census.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), ensure_ascii=False, indent=2))
