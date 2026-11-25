from __future__ import annotations

import glob
import hashlib
import json
import lzma
import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .config import (
    MAX_SELECTED_SNAPSHOTS,
    MIN_SEGMENT_MOTION_A,
    MIN_SEGMENT_SNAPSHOTS,
    MIN_SNAPSHOTS,
    SOURCE_ARCHIVE,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_SPLIT,
)


ENERGY_RE = re.compile(r"(?:^|\s)energy=([-+0-9.eE]+)")
LATTICE_RE = re.compile(r'Lattice="([^"]+)"')


@dataclass(frozen=True)
class Snapshot:
    frame_number: int
    shard: int
    row: int
    reference_energy: float
    energy: float
    positions: np.ndarray
    symbols: tuple[str, ...]
    tags: np.ndarray
    cell: np.ndarray


def _shard_number(path: str | Path) -> int:
    return int(Path(path).name.split(".", 1)[0])


def _parse_annotation(raw: str) -> tuple[str, int, float]:
    sid, frame, reference = raw.strip().strip("'\"").split(",")
    return sid, int(frame.removeprefix("frame")), float(reference)


def _read_structure(handle) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, np.ndarray, float] | None:
    first = handle.readline()
    if not first:
        return None
    atom_count = int(first.strip())
    header = handle.readline().strip()
    atom_rows = [handle.readline().split() for _ in range(atom_count)]
    if any(len(parts) < 6 for parts in atom_rows):
        raise ValueError("OC20 extxyz row lacks expected symbol/position/tag fields")
    lattice_match = LATTICE_RE.search(header)
    energy_match = ENERGY_RE.search(header)
    if lattice_match is None or energy_match is None:
        raise ValueError("OC20 extxyz header lacks lattice or energy")
    positions = np.asarray(
        [[float(value) for value in parts[1:4]] for parts in atom_rows],
        dtype="<f8",
    )
    symbols = tuple(parts[0] for parts in atom_rows)
    tags = np.asarray([int(parts[5]) for parts in atom_rows], dtype="<i2")
    cell = np.asarray(
        [float(value) for value in lattice_match.group(1).split()], dtype="<f8"
    ).reshape(3, 3)
    energy = float(energy_match.group(1))
    if not (
        np.isfinite(positions).all()
        and np.isfinite(cell).all()
        and math.isfinite(energy)
    ):
        raise ValueError("OC20 structure contains non-finite values")
    return positions, symbols, tags, cell, energy


def _annotation_inventory(source_root: Path) -> tuple[dict[str, list[tuple[int, int, int, float]]], int]:
    records: dict[str, list[tuple[int, int, int, float]]] = defaultdict(list)
    txt_paths = sorted(
        glob.glob(str(source_root / "*.txt.xz")), key=_shard_number
    )
    if len(txt_paths) != 200:
        raise ValueError(f"expected 200 OC20 annotation shards, found {len(txt_paths)}")
    structure_count = 0
    for txt_path in txt_paths:
        shard = _shard_number(txt_path)
        with lzma.open(txt_path, "rt", encoding="utf-8") as handle:
            for row, raw in enumerate(handle):
                sid, frame, reference = _parse_annotation(raw)
                if not math.isfinite(reference):
                    raise ValueError(f"non-finite reference energy in shard {shard} row {row}")
                records[sid].append((frame, shard, row, reference))
                structure_count += 1
    return records, structure_count


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE provenance (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE systems (
          sid TEXT PRIMARY KEY,
          snapshot_count INTEGER NOT NULL,
          frame_min INTEGER NOT NULL,
          frame_max INTEGER NOT NULL,
          atom_count INTEGER NOT NULL,
          adsorbate_atom_count INTEGER NOT NULL,
          symbols_json TEXT NOT NULL,
          tags_blob BLOB NOT NULL,
          order_key TEXT NOT NULL UNIQUE
        );
        CREATE TABLE snapshots (
          sid TEXT NOT NULL,
          frame_number INTEGER NOT NULL,
          shard INTEGER NOT NULL,
          source_row INTEGER NOT NULL,
          reference_energy REAL NOT NULL,
          energy REAL NOT NULL,
          positions_blob BLOB NOT NULL,
          cell_blob BLOB NOT NULL,
          PRIMARY KEY (sid, frame_number),
          FOREIGN KEY (sid) REFERENCES systems(sid)
        );
        CREATE INDEX snapshots_sid_frame ON snapshots(sid, frame_number);
        """
    )


def _verify_source_archive(source_archive: Path) -> None:
    if source_archive.name != SOURCE_ARCHIVE:
        raise ValueError(f"expected source archive named {SOURCE_ARCHIVE}")
    if source_archive.stat().st_size != SOURCE_ARCHIVE_BYTES:
        raise ValueError("source archive byte size does not match the pinned release")
    digest = hashlib.sha256()
    with source_archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SOURCE_ARCHIVE_SHA256:
        raise ValueError("source archive SHA-256 does not match the pinned release")


def prepare_source(
    source_archive: str | Path,
    source_root: str | Path,
    database: str | Path,
    inventory_path: str | Path,
) -> dict:
    source_archive = Path(source_archive).resolve()
    source_root = Path(source_root).resolve()
    database = Path(database).resolve()
    inventory_path = Path(inventory_path).resolve()
    if database.exists() or inventory_path.exists():
        raise FileExistsError("source database/inventory already exists; refusing overwrite")
    _verify_source_archive(source_archive)
    extxyz_paths = sorted(
        glob.glob(str(source_root / "*.extxyz.xz")), key=_shard_number
    )
    if len(extxyz_paths) != 200:
        raise ValueError(f"expected 200 OC20 structure shards, found {len(extxyz_paths)}")

    records, structure_count = _annotation_inventory(source_root)
    eligible_records: dict[str, list[tuple[int, int, int, float]]] = {}
    rejected_counts = defaultdict(int)
    for sid, items in records.items():
        ordered = sorted(items)
        frames = [item[0] for item in ordered]
        if len(items) < MIN_SNAPSHOTS:
            rejected_counts[f"fewer_than_{MIN_SNAPSHOTS}_snapshots"] += 1
        elif len(set(frames)) != len(frames) or any(
            left >= right for left, right in zip(frames, frames[1:])
        ):
            rejected_counts["duplicate_or_nonincreasing_frame_number"] += 1
        else:
            eligible_records[sid] = ordered

    wanted_by_shard: dict[int, dict[int, tuple[str, int, float]]] = defaultdict(dict)
    for sid, items in eligible_records.items():
        for frame, shard, row, reference in items:
            wanted_by_shard[shard][row] = (sid, frame, reference)

    database.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_database = database.with_name(database.name + ".partial")
    if temporary_database.exists():
        raise FileExistsError(f"partial database already exists: {temporary_database}")
    connection = sqlite3.connect(temporary_database)
    _create_schema(connection)
    provenance = {
        "source_archive": SOURCE_ARCHIVE,
        "source_archive_bytes": str(SOURCE_ARCHIVE_BYTES),
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "source_split": SOURCE_SPLIT,
        "structure_count": str(structure_count),
        "system_count": str(len(records)),
    }
    connection.executemany(
        "INSERT INTO provenance(key, value) VALUES (?, ?)", provenance.items()
    )

    signatures: dict[str, tuple[tuple[str, ...], bytes]] = {}
    inserted_counts: dict[str, int] = defaultdict(int)
    invalid_sids: set[str] = set()
    for extxyz_path in extxyz_paths:
        shard = _shard_number(extxyz_path)
        wanted = wanted_by_shard.get(shard, {})
        with lzma.open(extxyz_path, "rt", encoding="utf-8") as handle:
            row = 0
            while True:
                parsed = _read_structure(handle)
                if parsed is None:
                    break
                if row in wanted:
                    sid, frame, reference = wanted[row]
                    positions, symbols, tags, cell, energy = parsed
                    signature = (symbols, tags.tobytes())
                    prior = signatures.setdefault(sid, signature)
                    if prior != signature:
                        invalid_sids.add(sid)
                    connection.execute(
                        "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            sid,
                            frame,
                            shard,
                            row,
                            reference,
                            energy,
                            positions.tobytes(),
                            cell.tobytes(),
                        ),
                    )
                    inserted_counts[sid] += 1
                row += 1
        if row != sum(1 for _ in lzma.open(source_root / f"{shard}.txt.xz", "rt")):
            raise ValueError(f"annotation/structure row mismatch in shard {shard}")
        connection.commit()

    for sid in invalid_sids:
        connection.execute("DELETE FROM snapshots WHERE sid = ?", (sid,))
        rejected_counts["inconsistent_atom_identity_or_tags"] += 1
    preliminary = []
    for sid, items in eligible_records.items():
        if sid in invalid_sids:
            continue
        if inserted_counts[sid] != len(items):
            raise ValueError(f"missing structure rows for {sid}")
        symbols, tag_bytes = signatures[sid]
        tags = np.frombuffer(tag_bytes, dtype="<i2")
        order_key = hashlib.sha256(sid.encode()).hexdigest()
        connection.execute(
            "INSERT INTO systems VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sid,
                len(items),
                items[0][0],
                items[-1][0],
                len(symbols),
                int(np.count_nonzero(tags == 2)),
                json.dumps(symbols, separators=(",", ":")),
                tag_bytes,
                order_key,
            ),
        )
        preliminary.append(
            {
                "system_id": sid,
                "snapshot_count": len(items),
                "frame_min": items[0][0],
                "frame_max": items[-1][0],
                "order_key": order_key,
            }
        )
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.close()

    accepted = []
    motion_rejected = []
    for item in preliminary:
        trajectory = unwrap_trajectory(load_trajectory(temporary_database, item["system_id"]))
        input_segment, target_segment = selected_segments(
            trajectory, MAX_SELECTED_SNAPSHOTS
        )
        mask = input_segment[0].tags == 2
        if not np.any(mask):
            mask = input_segment[0].tags > 0
        if not np.any(mask):
            mask = np.ones(len(input_segment[0].tags), dtype=bool)
        input_motion = segment_max_rms_motion(input_segment, mask)
        target_motion = segment_max_rms_motion(target_segment, mask)
        if min(input_motion, target_motion) < MIN_SEGMENT_MOTION_A:
            motion_rejected.append(item["system_id"])
            rejected_counts["insufficient_dynamic_motion"] += 1
            continue
        item["input_max_rms_motion_A"] = round(input_motion, 8)
        item["target_max_rms_motion_A"] = round(target_motion, 8)
        accepted.append(item)
    if motion_rejected:
        connection = sqlite3.connect(temporary_database)
        connection.executemany(
            "DELETE FROM snapshots WHERE sid = ?",
            ((sid,) for sid in motion_rejected),
        )
        connection.executemany(
            "DELETE FROM systems WHERE sid = ?",
            ((sid,) for sid in motion_rejected),
        )
        connection.commit()
        connection.close()
    accepted.sort(key=lambda item: (item["order_key"], item["system_id"]))
    inventory_identity = {
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "minimum_snapshots": MIN_SNAPSHOTS,
        "minimum_segment_motion_A": MIN_SEGMENT_MOTION_A,
        "candidates": accepted,
        "rejected_counts": dict(sorted(rejected_counts.items())),
    }
    inventory = {
        "schema": "task598-source-inventory/1",
        **inventory_identity,
        "source_structure_count": structure_count,
        "source_system_count": len(records),
        "candidate_count": len(accepted),
        "inventory_sha256": hashlib.sha256(
            json.dumps(
                inventory_identity, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
    }
    temporary_inventory = inventory_path.with_name(inventory_path.name + ".partial")
    temporary_inventory.write_text(json.dumps(inventory, indent=2) + "\n")
    temporary_database.replace(database)
    temporary_inventory.replace(inventory_path)
    return inventory


def load_inventory(path: str | Path) -> dict:
    inventory = json.loads(Path(path).read_text(encoding="utf-8"))
    if inventory.get("schema") != "task598-source-inventory/1":
        raise ValueError("unsupported Task598 source inventory")
    if inventory.get("minimum_snapshots") != MIN_SNAPSHOTS:
        raise ValueError("source inventory minimum snapshot contract is stale")
    if inventory.get("minimum_segment_motion_A") != MIN_SEGMENT_MOTION_A:
        raise ValueError("source inventory motion contract is stale")
    if any(
        candidate.get("snapshot_count", 0) < MIN_SNAPSHOTS
        for candidate in inventory.get("candidates", [])
    ):
        raise ValueError("source inventory contains a trajectory that is too short")
    identity = {
        "source_archive_sha256": inventory["source_archive_sha256"],
        "minimum_snapshots": inventory["minimum_snapshots"],
        "minimum_segment_motion_A": inventory["minimum_segment_motion_A"],
        "candidates": inventory["candidates"],
        "rejected_counts": inventory["rejected_counts"],
    }
    observed = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if observed != inventory["inventory_sha256"]:
        raise ValueError("source inventory digest mismatch")
    return inventory


def load_trajectory(database: str | Path, sid: str) -> list[Snapshot]:
    connection = sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True)
    system = connection.execute(
        "SELECT symbols_json, tags_blob, snapshot_count FROM systems WHERE sid = ?",
        (sid,),
    ).fetchone()
    if system is None:
        raise KeyError(f"unknown system_id: {sid}")
    symbols = tuple(json.loads(system[0]))
    tags = np.frombuffer(system[1], dtype="<i2").copy()
    rows = connection.execute(
        """
        SELECT frame_number, shard, source_row, reference_energy, energy,
               positions_blob, cell_blob
        FROM snapshots WHERE sid = ? ORDER BY frame_number
        """,
        (sid,),
    ).fetchall()
    connection.close()
    if len(rows) != system[2]:
        raise ValueError(f"indexed snapshot count mismatch for {sid}")
    atom_count = len(symbols)
    return [
        Snapshot(
            frame_number=row[0],
            shard=row[1],
            row=row[2],
            reference_energy=row[3],
            energy=row[4],
            positions=np.frombuffer(row[5], dtype="<f8").reshape(atom_count, 3).copy(),
            symbols=symbols,
            tags=tags.copy(),
            cell=np.frombuffer(row[6], dtype="<f8").reshape(3, 3).copy(),
        )
        for row in rows
    ]


def evenly_spaced_indices(length: int, maximum: int) -> np.ndarray:
    if length <= maximum:
        return np.arange(length, dtype=int)
    return np.unique(np.rint(np.linspace(0, length - 1, maximum)).astype(int))


def selected_segments(trajectory: list[Snapshot], maximum: int) -> tuple[list[Snapshot], list[Snapshot]]:
    selected = [trajectory[index] for index in evenly_spaced_indices(len(trajectory), maximum)]
    midpoint = len(selected) // 2
    input_segment, target_segment = selected[:midpoint], selected[midpoint:]
    if (
        len(input_segment) < MIN_SEGMENT_SNAPSHOTS
        or len(target_segment) < MIN_SEGMENT_SNAPSHOTS
    ):
        raise ValueError(
            "each continuation segment must contain at least "
            f"{MIN_SEGMENT_SNAPSHOTS} snapshots"
        )
    input_frames = {snapshot.frame_number for snapshot in input_segment}
    target_frames = {snapshot.frame_number for snapshot in target_segment}
    if input_frames & target_frames or max(input_frames) >= min(target_frames):
        raise ValueError("Input and Target source windows must be disjoint and ordered")
    return input_segment, target_segment


def segment_max_rms_motion(segment: list[Snapshot], mask: np.ndarray) -> float:
    origin = segment[0].positions[mask]
    return max(
        float(np.sqrt(np.mean(np.sum((snapshot.positions[mask] - origin) ** 2, axis=1))))
        for snapshot in segment[1:]
    )


def unwrap_trajectory(trajectory: list[Snapshot]) -> list[Snapshot]:
    if not trajectory:
        raise ValueError("trajectory is empty")
    positions = np.stack([snapshot.positions for snapshot in trajectory])
    cells = np.stack([snapshot.cell for snapshot in trajectory])
    deltas = positions[1:] - positions[:-1]
    corrected = np.empty_like(deltas)
    if np.allclose(cells, cells[0], rtol=0.0, atol=1e-10):
        inverse = np.linalg.inv(cells[0])
        fractional = deltas @ inverse
        fractional -= np.rint(fractional)
        corrected[:] = fractional @ cells[0]
    else:
        for index, (delta, cell) in enumerate(zip(deltas, cells[:-1])):
            fractional = delta @ np.linalg.inv(cell)
            fractional -= np.rint(fractional)
            corrected[index] = fractional @ cell
    unwrapped_array = np.empty_like(positions)
    unwrapped_array[0] = positions[0]
    unwrapped_array[1:] = positions[0] + np.cumsum(corrected, axis=0)
    return [
        Snapshot(
            frame_number=snapshot.frame_number,
            shard=snapshot.shard,
            row=snapshot.row,
            reference_energy=snapshot.reference_energy,
            energy=snapshot.energy,
            positions=unwrapped_positions,
            symbols=snapshot.symbols,
            tags=snapshot.tags,
            cell=snapshot.cell,
        )
        for snapshot, unwrapped_positions in zip(trajectory, unwrapped_array)
    ]
