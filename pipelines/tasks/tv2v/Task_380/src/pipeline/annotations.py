"""MARS annotation parsing and the frozen four-class behavior mapping."""

from __future__ import annotations

import re
from pathlib import Path

INVESTIGATION = {
    "closeinvestigate",
    "closeinvestigation",
    "investigation",
    "sniff_genitals",
    "sniffurogenital",
    "sniffgenitals",
    "agg_investigation",
    "approach",
    "sniff_face",
    "sniffface",
    "anogen-investigation",
    "head-investigation",
    "sniff_body",
    "body-investigation",
}
MOUNT = {"mount", "aggressivemount", "mount_attempt"}
ATTACK = {"attack", "intruder_attacks"}
CANONICAL_LABELS = ("attack", "investigation", "mount", "other")


def normalize_behavior(value: str) -> str:
    label = " ".join(value.strip().lower().split()).replace(" ", "")
    if label in ATTACK:
        return "attack"
    if label in INVESTIGATION:
        return "investigation"
    if label in MOUNT:
        return "mount"
    return "other"


def choose_annotation(directory: str | Path) -> Path:
    root = Path(directory)
    txt = sorted(root.glob("*.txt"))
    annot = sorted(root.glob("*.annot"))
    # This is the ordering in the official MARS data_reader.py.
    selected = txt or annot
    if len(selected) != 1:
        raise ValueError(f"recording must resolve to one preferred annotation: {root}")
    return selected[0]


def annotation_frame_count(path: str | Path) -> int:
    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    if source.suffix.lower() == ".txt":
        ends = []
        for line in text.splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit() and fields[1].isdigit():
                ends.append(int(fields[1]))
        if not ends:
            raise ValueError("Caltech annotation has no frame bouts")
        return max(ends)
    stop = re.search(r"Annotation stop (frame|time):\s*([0-9.eE+-]+)", text)
    fps = re.search(r"Annotation framerate:\s*([0-9.eE+-]+)", text)
    if stop is None:
        raise ValueError("BENTO annotation has no stop frame/time")
    value = float(stop.group(2))
    if stop.group(1) == "time":
        value *= float(fps.group(1)) if fps else 30.0
    return round(value)


def _parse_bento(path: Path, expected_frames: int) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    labels = ["other"] * expected_frames
    try:
        channel_index = next(
            i for i, line in enumerate(lines) if line.startswith("Ch1---")
        )
    except StopIteration as exc:
        raise ValueError("BENTO annotation has no Ch1 channel") from exc
    fps_match = next(
        (re.search(r"Annotation framerate:\s*([0-9.eE+-]+)", line) for line in lines),
        None,
    )
    fps = float(fps_match.group(1)) if fps_match else 30.0
    current = "other"
    for line in lines[channel_index + 1 :]:
        stripped = line.strip()
        if stripped.startswith(">"):
            current = normalize_behavior(stripped[1:])
            continue
        fields = stripped.split()
        if len(fields) < 2:
            continue
        try:
            start_raw, stop_raw = fields[:2]
            if (
                "." in start_raw
                or "." in stop_raw
                or "e" in start_raw.lower()
                or "e" in stop_raw.lower()
            ):
                start = round(float(start_raw) * fps) - 1
                stop = round(float(stop_raw) * fps)
            else:
                start = int(start_raw) - 1
                stop = int(stop_raw)
        except ValueError:
            continue
        for index in range(max(0, start), min(expected_frames, stop)):
            labels[index] = current
    return labels


def _parse_caltech(path: Path, expected_frames: int) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0].strip() != "Caltech Behavior Annotator - Annotation File":
        raise ValueError("Caltech annotation header is invalid")
    names: list[str] = []
    index = 3
    while index < len(lines) and lines[index].strip():
        names.append(lines[index].split()[0])
        index += 1
    streams: list[list[tuple[int, int, str]]] = []
    while index < len(lines):
        while index < len(lines) and not lines[index].strip():
            index += 1
        if index >= len(lines):
            break
        if not re.match(r"^S\d+:", lines[index].strip()):
            index += 1
            continue
        index += 2
        bouts: list[tuple[int, int, str]] = []
        while index < len(lines) and lines[index].strip():
            fields = lines[index].split()
            if len(fields) >= 3 and fields[0].isdigit() and fields[1].isdigit():
                bouts.append((int(fields[0]) - 1, int(fields[1]), fields[2]))
            index += 1
        streams.append(bouts)
    if not streams:
        raise ValueError("Caltech annotation has no streams")
    # Match the official reader: use the stream with more behavior bouts.
    bouts = max(enumerate(streams), key=lambda item: (len(item[1]), item[0]))[1]
    labels = ["other"] * expected_frames
    for start, stop, name in bouts:
        mapped = normalize_behavior(name)
        for frame in range(max(0, start), min(expected_frames, stop)):
            labels[frame] = mapped
    return labels


def load_frame_labels(path: str | Path, expected_frames: int) -> list[str]:
    source = Path(path)
    if expected_frames <= 0:
        raise ValueError("expected frame count must be positive")
    if source.suffix.lower() == ".txt":
        labels = _parse_caltech(source, expected_frames)
    elif source.suffix.lower() == ".annot":
        labels = _parse_bento(source, expected_frames)
    else:
        raise ValueError(f"unsupported annotation suffix: {source.suffix}")
    if len(labels) != expected_frames or any(
        label not in CANONICAL_LABELS for label in labels
    ):
        raise ValueError("annotation mapping did not produce the frozen label set")
    return labels
