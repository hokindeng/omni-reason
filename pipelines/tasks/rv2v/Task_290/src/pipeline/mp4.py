from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Iterator


def _boxes(data: bytes, start: int = 0, end: int | None = None) -> Iterator[tuple[str, int, int]]:
    end = len(data) if end is None else end
    position = start
    while position + 8 <= end:
        size = struct.unpack(">I", data[position : position + 4])[0]
        kind = data[position + 4 : position + 8].decode("latin1")
        header = 8
        if size == 1:
            if position + 16 > end:
                raise ValueError("truncated extended MP4 box")
            size = struct.unpack(">Q", data[position + 8 : position + 16])[0]
            header = 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            raise ValueError(f"invalid MP4 box: {kind}")
        yield kind, position + header, position + size
        position += size


def _child(data: bytes, parent: tuple[int, int], kind: str) -> tuple[int, int]:
    matches = [(begin, end) for name, begin, end in _boxes(data, *parent) if name == kind]
    if len(matches) != 1:
        raise ValueError(f"expected one MP4 {kind} box, observed {len(matches)}")
    return matches[0]


def probe_mp4(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    top = {name: (begin, end) for name, begin, end in _boxes(data)}
    if "moov" not in top:
        raise ValueError(f"MP4 has no moov box: {path}")
    tracks: list[dict[str, object]] = []
    for name, track_begin, track_end in _boxes(data, *top["moov"]):
        if name != "trak":
            continue
        mdia = _child(data, (track_begin, track_end), "mdia")
        hdlr = _child(data, mdia, "hdlr")
        handler = data[hdlr[0] + 8 : hdlr[0] + 12].decode("latin1")
        if handler != "vide":
            tracks.append({"handler": handler})
            continue
        mdhd = _child(data, mdia, "mdhd")
        version = data[mdhd[0]]
        if version == 1:
            timescale = struct.unpack(">I", data[mdhd[0] + 20 : mdhd[0] + 24])[0]
            duration = struct.unpack(">Q", data[mdhd[0] + 24 : mdhd[0] + 32])[0]
        elif version == 0:
            timescale = struct.unpack(">I", data[mdhd[0] + 12 : mdhd[0] + 16])[0]
            duration = struct.unpack(">I", data[mdhd[0] + 16 : mdhd[0] + 20])[0]
        else:
            raise ValueError(f"unsupported mdhd version: {version}")
        if timescale <= 0 or duration <= 0:
            raise ValueError("invalid MP4 timebase")
        minf = _child(data, mdia, "minf")
        stbl = _child(data, minf, "stbl")
        stsd = _child(data, stbl, "stsd")
        stsz = _child(data, stbl, "stsz")
        sample_count = struct.unpack(">I", data[stsz[0] + 8 : stsz[0] + 12])[0]
        entry_count = struct.unpack(">I", data[stsd[0] + 4 : stsd[0] + 8])[0]
        if entry_count != 1:
            raise ValueError(f"expected one video sample entry, observed {entry_count}")
        entry = stsd[0] + 8
        codec = data[entry + 4 : entry + 8].decode("latin1")
        width, height = struct.unpack(">HH", data[entry + 32 : entry + 36])
        duration_seconds = duration / timescale
        tracks.append(
            {
                "handler": handler,
                "codec": codec,
                "width": width,
                "height": height,
                "fps": sample_count / duration_seconds,
                "num_frames": sample_count,
                "duration_seconds": duration_seconds,
            }
        )
    video_tracks = [track for track in tracks if track["handler"] == "vide"]
    if len(video_tracks) != 1:
        raise ValueError(f"expected one video track, observed {len(video_tracks)}")
    result = dict(video_tracks[0])
    result["has_audio"] = any(track["handler"] == "soun" for track in tracks)
    result["bytes"] = len(data)
    return result


def assert_decodable(path: Path) -> None:
    import imageio_ffmpeg

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"video does not fully decode: {path.name}")
