#!/usr/bin/env python3
"""Verify and stream-extract the official multipart SSv2 package."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath


PART_SHA256 = (
    "df05cdf88f3c6801ee2afcaa0869996eba86aa7b432633bc98d442d69fc18a0a",
    "ebf3ef54d2fe70cbfeb1cf1bc157eca994c735623d5e94e6d9fb724b288c060e",
    "eca075e00aad50ed0ab23d632faff874bf4e96721caff2bec1c94be4662ba9d4",
    "c2aa754aa7f77cd27664e04f9d6c18eaca0ffe8e59372e42ceb6c63194825717",
    "a49abeaeb772154b1701a4e08ef1fd4f68cad33ed621363fed22b0a1b8f5db6d",
    "e23ec013844d670f987ba659bc4df0d8ff4e94619e92f0a738902d74fdbbd134",
    "8978f686c32223670d87495e2a1ddd6c68a509f96025c1efd15cf3177e66b5cd",
    "c87e02e848619e2f649b982829f185b3fbb4fe7a3d00499f6d18b2f6cc4d1d14",
    "f5daa981a47d88cc3c175b802cced758b1152c59f939ef4269128945c9d8019c",
    "7b22194e9822fe7d334876fac0fdb181ff641e02e1cd3435c07403d56188c935",
    "a9c3c754cf372c0d8a17429fe1072e805824f9bbf9da7b11b726246a41523307",
    "e90dca19b8c0f7c528b21863fb980ad1fa80503fa8751006ce108603f3cfed0c",
    "4760e45e36b97a35ae07dfb1fde40d0d08b52b8b2aafe38c80ed565e3007fc44",
    "ba9d3ab80bb4cf294944b910ba7f9303bc3affe583e505a5689a55fe16842c92",
    "8215d7f1f9f5071683efae5734af8b9ad21216e44de3157a40fb8d2b0345713f",
    "efeef5e703dabb1571cca1a1afa44ac538c17f21a19c823268bf409741bc6164",
    "ecc2093dd0827d2aeab0776293c6a1f3757983e6456ecc9809733503bbde14ed",
    "c97d33deb8c76838679e0cf8cb0ef0c5465dff6dcee88cf9aade5c949a3c34ce",
    "25c20929bcb3fa4a8e974b9c6b2428c5d8ff3165672906af68ebfd3948e9f604",
    "31a2b5eea3881f30d392680b07ab34a8f48ba033f4a899dd050c46fde3e0ba2a",
)
PART_SIZES = (1_000_000_000,) * 19 + (444_975_475,)
PART_STEM = "20bn-something-something-v2-"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verified_parts(parts_dir: Path) -> list[Path]:
    parts: list[Path] = []
    for index, (expected_size, expected_sha256) in enumerate(
        zip(PART_SIZES, PART_SHA256, strict=True)
    ):
        path = parts_dir / f"{PART_STEM}{index:02d}"
        if not path.is_file():
            raise FileNotFoundError(f"missing package part: {path}")
        if path.stat().st_size != expected_size:
            raise ValueError(
                f"package part {path.name} has {path.stat().st_size} bytes; "
                f"expected {expected_size}"
            )
        observed = sha256_file(path)
        if observed != expected_sha256:
            raise ValueError(
                f"package part {path.name} SHA-256 {observed}; expected {expected_sha256}"
            )
        parts.append(path)
    extras = sorted(
        path.name
        for path in parts_dir.glob(f"{PART_STEM}*")
        if path.name not in {part.name for part in parts}
        and not path.name.endswith(".aria2")
    )
    if extras:
        raise ValueError(f"unexpected package parts: {extras}")
    return parts


class MultipartReader(io.RawIOBase):
    """Present an ordered list of package parts as one read-only byte stream."""

    def __init__(self, parts: list[Path]) -> None:
        super().__init__()
        self._parts = iter(parts)
        self._handle: io.BufferedReader | None = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        view = memoryview(buffer)
        written = 0
        while written < len(view):
            if self._handle is None:
                try:
                    self._handle = next(self._parts).open("rb")
                except StopIteration:
                    break
            count = self._handle.readinto(view[written:])
            if count:
                written += count
            else:
                self._handle.close()
                self._handle = None
        return written

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        super().close()


def _video_id(member_name: str) -> str | None:
    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".webm":
        return None
    if len(path.parts) != 2 or path.parts[0] != "20bn-something-something-v2":
        return None
    video_id = path.stem
    return video_id if video_id.isdecimal() else None


def extract_package(
    parts: list[Path], destination: Path, selected_video_ids: set[str]
) -> dict[str, object]:
    video_dir = destination / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, object]] = []
    observed_members = 0
    with MultipartReader(parts) as raw_stream:
        with io.BufferedReader(raw_stream, buffer_size=8 * 1024 * 1024) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    video_id = _video_id(member.name)
                    if video_id is None:
                        raise ValueError(f"unexpected package file member: {member.name}")
                    observed_members += 1
                    if selected_video_ids and video_id not in selected_video_ids:
                        continue
                    output = video_dir / f"{video_id}.webm"
                    if output.exists():
                        if output.stat().st_size != member.size:
                            raise ValueError(f"existing extraction size mismatch: {output}")
                        state = "verified-existing"
                    else:
                        source = archive.extractfile(member)
                        if source is None:
                            raise ValueError(f"cannot read package member: {member.name}")
                        temporary = output.with_suffix(".webm.partial")
                        with temporary.open("xb") as handle:
                            while chunk := source.read(8 * 1024 * 1024):
                                handle.write(chunk)
                        temporary.replace(output)
                        state = "created"
                    extracted.append(
                        {
                            "video_id": video_id,
                            "bytes": output.stat().st_size,
                            "sha256": sha256_file(output),
                            "state": state,
                        }
                    )
    if observed_members != 220_847:
        raise ValueError(f"package member count {observed_members}; expected 220847")
    observed_ids = {str(item["video_id"]) for item in extracted}
    if selected_video_ids and observed_ids != selected_video_ids:
        missing = sorted(selected_video_ids - observed_ids, key=int)
        raise ValueError(f"selected videos absent from package: {missing}")
    return {
        "schema_version": "task234-package-extraction/1",
        "package_member_count": observed_members,
        "selected_video_ids": sorted(selected_video_ids, key=int),
        "extracted_count": len(extracted),
        "extracted": sorted(extracted, key=lambda item: int(str(item["video_id"]))),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument(
        "--video-id",
        action="append",
        default=[],
        help="Extract only this numeric video ID; repeat for a Gate B subset",
    )
    parser.add_argument("--audit-output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = set(args.video_id)
    if any(not video_id.isdecimal() for video_id in selected):
        raise SystemExit("--video-id values must be decimal SSv2 IDs")
    parts = verified_parts(args.parts_dir.resolve())
    result = extract_package(parts, args.destination.resolve(), selected)
    result["package_parts"] = [
        {
            "name": part.name,
            "bytes": part.stat().st_size,
            "sha256": PART_SHA256[index],
        }
        for index, part in enumerate(parts)
    ]
    output = args.audit_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps({"audit": str(output), **result}, sort_keys=True))


if __name__ == "__main__":
    main()
