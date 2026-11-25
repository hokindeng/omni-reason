#!/usr/bin/env python3
"""Resolve the Gate B plan against pinned metadata and retained Raw tar shards."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

import pyarrow.parquet as pq  # noqa: E402
from src.pipeline.config import RAW_PREFIX  # noqa: E402
from src.pipeline.pipeline import load_catalog  # noqa: E402
from src.pipeline.selection import choose_window_start  # noqa: E402


def _csv_rows(archive: tarfile.TarFile, member: tarfile.TarInfo) -> list[dict]:
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"cannot read tar member: {member.name}")
    text = (line.decode("utf-8-sig") for line in stream)
    return list(csv.DictReader(text))


def _playlist_segments(
    archive: tarfile.TarFile, playlist: tarfile.TarInfo
) -> list[str]:
    stream = archive.extractfile(playlist)
    if stream is None:
        raise ValueError("cannot read playlist")
    prefix = str(PurePosixPath(playlist.name).parent) + "/"
    values = []
    for line in stream.read().decode("utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            path = str(PurePosixPath(prefix + line))
            if ".." in PurePosixPath(path).parts:
                raise ValueError("unsafe HLS segment path")
            values.append(path)
    if not values:
        raise ValueError("empty HLS playlist")
    return values


def _probe_playlist(
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    playlist: tarfile.TarInfo,
) -> tuple[int, int, int]:
    with tempfile.TemporaryDirectory(prefix="task552-playlist-") as temporary:
        root = Path(temporary)
        names = [playlist.name, *_playlist_segments(archive, playlist)]
        for name in names:
            member = members.get(name)
            if member is None or not member.isfile():
                raise ValueError(f"playlist dependency is absent: {name}")
            relative = PurePosixPath(name).relative_to(
                PurePosixPath(playlist.name).parents[1]
            )
            target = root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            incoming = archive.extractfile(member)
            if incoming is None:
                raise ValueError(f"cannot read: {name}")
            with target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        local_playlist = root.joinpath(
            *PurePosixPath(playlist.name)
            .relative_to(PurePosixPath(playlist.name).parents[1])
            .parts
        )
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_packets",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_packets,width,height",
                "-of",
                "json",
                str(local_playlist),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(result.stdout).get("streams", [])
        if (
            len(streams) != 1
            or not str(streams[0].get("nb_read_packets", "")).isdigit()
            or not all(
                isinstance(streams[0].get(key), int) for key in ("width", "height")
            )
        ):
            raise ValueError("ffprobe did not return one video stream profile")
        return (
            int(streams[0]["nb_read_packets"]),
            streams[0]["width"],
            streams[0]["height"],
        )


def resolve_members(archive_path: Path, row: dict) -> tuple[str, str, str, float]:
    folder = row["folder"].rstrip("/")
    ride_id = str(row["ride_id"])
    with tarfile.open(archive_path, "r:") as archive:
        members = {member.name: member for member in archive.getmembers()}
        timestamp_name = f"{folder}/front_camera_timestamps_{ride_id}.csv"
        gps_name = f"{folder}/gps_data_{ride_id}.csv"
        if timestamp_name not in members or gps_name not in members:
            raise ValueError(f"ride {ride_id} lacks front timestamps or GPS")
        front_rows = _csv_rows(archive, members[timestamp_name])
        if len(front_rows) < 80:
            raise ValueError(
                f"ride {ride_id} has fewer than 80 timestamped front frames"
            )
        front_times = [float(item["timestamp"]) for item in front_rows]
        gps_rows = _csv_rows(archive, members[gps_name])
        gps_times = [
            float(item["timestamp"]) / 1000
            for item in gps_rows
            if (float(item["latitude"]), float(item["longitude"]))
            != (1000.0, 1000.0)
            and -90 <= float(item["latitude"]) <= 90
            and -180 <= float(item["longitude"]) <= 180
        ]
        playlists = [
            member
            for member in members.values()
            if member.isfile()
            and member.name.startswith(folder + "/recordings/")
            and member.name.endswith("_video.m3u8")
        ]
        if not playlists:
            raise ValueError(f"ride {ride_id} has no video playlist")
        scored = []
        for playlist in playlists:
            packets, width, height = _probe_playlist(archive, members, playlist)
            front_delta = abs(packets - len(front_rows))
            scored.append(
                (-(width * height), front_delta, playlist.name, packets, width, height)
            )
        scored.sort()
        best = scored[0]
        if best[1] > 1 or (len(scored) > 1 and scored[1][0] == best[0]):
            raise ValueError(
                f"cannot uniquely prove front playlist for ride {ride_id}: {scored}"
            )
        start_time = choose_window_start(front_times, gps_times)
        return best[2], timestamp_name, gps_name, start_time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=TASK_ROOT / "config/2026-09-20_gate-b-plan.json"
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if plan.get("schema_version") != "task552-gate-b-plan/1":
        raise ValueError("invalid Gate B plan")
    if (
        inventory.get("raw_prefix") != RAW_PREFIX
        or inventory.get("dataset_revision") != plan["dataset_revision"]
    ):
        raise ValueError("plan and retained Raw inventory disagree")
    raw_rows = {
        int(row["ride_id"]): row for row in pq.read_table(args.metadata).to_pylist()
    }
    place_index = {(item["city"], item["country"]): item for item in plan["places"]}
    candidates = []
    for planned in plan["candidates"]:
        source = raw_rows.get(int(planned["ride_id"]))
        if (
            source is None
            or source["front_footage_sec"] < 60
            or source["has_front_ts"] != 1
        ):
            raise ValueError(
                f"planned ride is absent or too short: {planned['ride_id']}"
            )
        if (source["city"], source["country"]) != (
            planned["source_city"],
            planned["source_country"],
        ):
            raise ValueError(
                f"official location label changed for ride {planned['ride_id']}"
            )
        shard_name = Path(source["shard"]).name
        playlist, timestamp, gps, start = resolve_members(
            args.archive_dir / shard_name, source
        )
        place = place_index[(planned["canonical_city"], planned["canonical_country"])]
        candidates.append(
            {
                "ride_id": str(source["ride_id"]),
                "folder": source["folder"],
                "shard": shard_name,
                "device_ref_id": source["device_ref_id"],
                "city": place["city"],
                "country": place["country"],
                "city_latitude": place["latitude"],
                "city_longitude": place["longitude"],
                "playlist_member": playlist,
                "timestamp_member": timestamp,
                "gps_member": gps,
                "window_start_time": start,
                "distractors": planned["distractors"],
            }
        )
    payload = {
        "schema_version": "task552-frodobots-candidate-catalog/2",
        "dataset_revision": plan["dataset_revision"],
        "places": plan["places"],
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    load_catalog(args.output, args.inventory)
    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate_count": len(candidates),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
