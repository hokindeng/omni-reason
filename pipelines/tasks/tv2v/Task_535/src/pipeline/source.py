from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


_SMOKE = re.compile(r"^with_smoke(\d+)\.mp4$", re.IGNORECASE)
_CLEAN = re.compile(r"^without_smoke(\d+)\.mp4$", re.IGNORECASE)


@dataclass(frozen=True)
class PairedSequence:
    sequence_id: str
    smoky: str
    clean: str
    frame_count_smoky: int
    frame_count_clean: int
    width: int
    height: int
    fps: float
    smoky_sha256: str
    clean_sha256: str
    annotation_files: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return (
            self.frame_count_smoky > 0
            and self.frame_count_smoky == self.frame_count_clean
            and self.width > 0
            and self.height > 0
            and self.fps > 0
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probe(path: Path) -> tuple[int, int, int, float]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path),
    ]
    try:
        raw = subprocess.check_output(command, text=True)
    except (OSError, subprocess.CalledProcessError):
        # OpenCV is a conservative local fallback for environments without ffprobe.
        try:
            import cv2
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError("decoder did not open file")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = 0
            while True:
                ok, _ = capture.read()
                if not ok:
                    break
                frame_count += 1
            capture.release()
            return width, height, frame_count, fps
        except Exception as exc:
            raise RuntimeError(f"video probe failed for {path}: install ffmpeg or OpenCV") from exc
    stream = json.loads(raw)["streams"][0]
    numerator, denominator = (int(x) for x in stream["r_frame_rate"].split("/", 1))
    return int(stream["width"]), int(stream["height"]), int(stream["nb_read_frames"]), numerator / denominator


def inventory_stsvd(root: Path, max_sequences: int | None = None) -> list[PairedSequence]:
    image_dir = root / "img_dir"
    clean_dir = root / "clean_dir"
    ann_dir = root / "ann_dir"
    if not image_dir.is_dir() or not clean_dir.is_dir():
        raise ValueError("STSVD root must contain img_dir/ and clean_dir/")
    smoky = {}
    clean = {}
    for path in image_dir.iterdir():
        match = _SMOKE.match(path.name)
        if match:
            smoky[match.group(1)] = path
    for path in clean_dir.iterdir():
        match = _CLEAN.match(path.name)
        if match:
            clean[match.group(1)] = path
    if set(smoky) != set(clean):
        raise ValueError(f"smoky/clean sequence mismatch: smoky-only={sorted(set(smoky)-set(clean))}, clean-only={sorted(set(clean)-set(smoky))}")
    ids = sorted(smoky, key=lambda value: int(value))
    if max_sequences is not None:
        ids = ids[:max_sequences]
    result = []
    for sequence_id in ids:
        smoky_path, clean_path = smoky[sequence_id], clean[sequence_id]
        sw, sh, sf, fps = _probe(smoky_path)
        cw, ch, cf, clean_fps = _probe(clean_path)
        if (sw, sh, sf) != (cw, ch, cf) or abs(fps - clean_fps) > 1e-6:
            raise ValueError(f"paired media mismatch for sequence {sequence_id}")
        annotations = ()
        if ann_dir.is_dir():
            # The published Drive release uses both `amb_smokeN.mp4` and the
            # shorter `ambN.mp4` spelling; preserve the observed spelling in
            # provenance instead of normalizing or silently dropping it.
            annotation_names = {
                f"diff_smoke{sequence_id}.mp4",
                f"amb_smoke{sequence_id}.mp4",
                f"amb{sequence_id}.mp4",
                f"ent_smoke{sequence_id}.mp4",
            }
            annotations = tuple(sorted(str(p.relative_to(ann_dir)) for p in ann_dir.rglob("*.mp4") if p.name in annotation_names))
        result.append(PairedSequence(sequence_id, str(smoky_path), str(clean_path), sf, cf, sw, sh, fps, _sha256(smoky_path), _sha256(clean_path), annotations))
    return result


def write_inventory(path: Path, sequences: list[PairedSequence]) -> None:
    payload = {"schema_version": "task535-source-inventory/1", "sequences": [asdict(item) for item in sequences]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
