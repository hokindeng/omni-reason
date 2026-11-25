from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import FRAMES_PER_SOURCE, WINDOW_FRAMES, WINDOWS_PER_SOURCE


@dataclass(frozen=True)
class Candidate:
    index: int
    device: str
    split: str
    sequence_id: str
    window_index: int
    input_frames: tuple[Path, ...]
    target_frames: tuple[Path, ...]

    @property
    def stable_key(self) -> str:
        return f"data_v2/{self.device}/{self.split}/{self.sequence_id}/w{self.window_index}"


def _frame_key(path: Path) -> tuple[str, int]:
    stem = path.stem
    sequence, frame = stem.rsplit("_", 1)
    return sequence, int(frame)


def inventory(raw_root: Path) -> list[Candidate]:
    candidates: list[Candidate] = []
    for device in ("iphone", "tcl"):
        for split in ("train", "test"):
            base = raw_root / device / split
            source = {_frame_key(p): p for p in (base / "source").glob("*.jpg")}
            target = {_frame_key(p): p for p in (base / "target").glob("*.jpg")}
            if not source or source.keys() != target.keys():
                raise ValueError(
                    f"unpaired or empty source/target inventory: {device}/{split}"
                )
            sequence_ids = sorted({key[0] for key in source})
            for sequence_id in sequence_ids:
                frame_numbers = sorted(
                    key[1] for key in source if key[0] == sequence_id
                )
                if len(frame_numbers) != FRAMES_PER_SOURCE:
                    raise ValueError(
                        f"{device}/{split}/{sequence_id} has {len(frame_numbers)} frames"
                    )
                for window_index in range(WINDOWS_PER_SOURCE):
                    numbers = frame_numbers[
                        window_index * WINDOW_FRAMES : (window_index + 1)
                        * WINDOW_FRAMES
                    ]
                    candidates.append(
                        Candidate(
                            index=len(candidates),
                            device=device,
                            split=split,
                            sequence_id=sequence_id,
                            window_index=window_index,
                            input_frames=tuple(
                                source[(sequence_id, n)] for n in numbers
                            ),
                            target_frames=tuple(
                                target[(sequence_id, n)] for n in numbers
                            ),
                        )
                    )
    return candidates
