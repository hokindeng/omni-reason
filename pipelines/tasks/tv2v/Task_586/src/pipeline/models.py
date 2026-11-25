from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    video_id: str
    sentence_id: str
    sentence_name: str
    start_seconds: float
    end_seconds: float
    sentence: str
    target_frames: int
    split_frame: int
    annotation_s3_uri: str
    annotation_version_id: str
    annotation_sha256: str
    source_archive_path: str
    source_archive_size: int
    source_archive_git_oid: str
    source_member: str
    source_member_size: int
    source_member_crc32: str

    @property
    def sample_id(self) -> str:
        return (
            "Task_586_how2sign_asl_sentence_prefix_reconstruction_"
            f"{self.index:09d}"
        )

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def input_frames(self) -> int:
        return self.target_frames - self.split_frame

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Candidate":
        return cls(
            index=int(row["index"]),
            split=str(row["split"]),
            video_id=str(row["video_id"]),
            sentence_id=str(row["sentence_id"]),
            sentence_name=str(row["sentence_name"]),
            start_seconds=float(row["start_seconds"]),
            end_seconds=float(row["end_seconds"]),
            sentence=str(row["sentence"]),
            target_frames=int(row["target_frames"]),
            split_frame=int(row["split_frame"]),
            annotation_s3_uri=str(row["annotation_s3_uri"]),
            annotation_version_id=str(row["annotation_version_id"]),
            annotation_sha256=str(row["annotation_sha256"]),
            source_archive_path=str(row["source_archive_path"]),
            source_archive_size=int(row["source_archive_size"]),
            source_archive_git_oid=str(row["source_archive_git_oid"]),
            source_member=str(row["source_member"]),
            source_member_size=int(row["source_member_size"]),
            source_member_crc32=str(row["source_member_crc32"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "split": self.split,
            "video_id": self.video_id,
            "sentence_id": self.sentence_id,
            "sentence_name": self.sentence_name,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "sentence": self.sentence,
            "target_frames": self.target_frames,
            "split_frame": self.split_frame,
            "annotation_s3_uri": self.annotation_s3_uri,
            "annotation_version_id": self.annotation_version_id,
            "annotation_sha256": self.annotation_sha256,
            "source_archive_path": self.source_archive_path,
            "source_archive_size": self.source_archive_size,
            "source_archive_git_oid": self.source_archive_git_oid,
            "source_member": self.source_member,
            "source_member_size": self.source_member_size,
            "source_member_crc32": self.source_member_crc32,
        }
