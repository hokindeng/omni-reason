"""Gate B sample generation for Task 434.

The source manifest establishes which SEVIR IR069/IR107/VIL event-footprint
triples are valid. This module consumes only a verified manifest publication,
checks the HDF5 ``id``/``file_index`` binding, renders the two required videos,
and writes the canonical four-file sample directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from core.base import FULL_COMMIT, compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    EXPECTED_GEOMETRY,
    FROZEN_RAW_ACQUISITION_RECEIPT_SHA256,
    FROZEN_RAW_INVENTORY_SHA256,
    FULL_EVENT_FRAMES,
    MODALITIES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PLAYBACK_FPS,
    PROMPT,
    TASK,
    TARGET_DISPLAY_SCALE,
    VIL_PALETTE_COLORS,
)
from .contracts import (
    REQUIRED_SAMPLE_FILES,
    validate_candidate,
    validate_model_visible_metadata,
)
from .rendering import compose_dual_ir_input, render_vil_display_sequence
from .raw_inventory import (
    RawInventoryEntry,
    RawInventoryError,
    verify_raw_inventory_publication,
)
from .source import verify_manifest_publication


INPUT_WIDTH = EXPECTED_GEOMETRY["ir069"][1] * 2 + EXPECTED_GEOMETRY["ir107"][1] * 2
INPUT_HEIGHT = EXPECTED_GEOMETRY["ir069"][0] * 2
TARGET_WIDTH = EXPECTED_GEOMETRY["vil"][1] * TARGET_DISPLAY_SCALE
TARGET_HEIGHT = EXPECTED_GEOMETRY["vil"][0] * TARGET_DISPLAY_SCALE
GATE_B_SELECTION_BINDING_SCHEMA = "task434-gate-b-selection-binding/1"


class GenerationError(RuntimeError):
    """Task 434 cannot safely materialize a requested sample."""


_VIL_CLASS_LOOKUP: np.ndarray | None = None


def _vil_class_lookup() -> np.ndarray:
    """Build the exact RGB24-to-palette oracle once per worker process."""
    global _VIL_CLASS_LOOKUP
    if _VIL_CLASS_LOOKUP is not None:
        return _VIL_CLASS_LOOKUP
    palette = np.asarray(VIL_PALETTE_COLORS, dtype=np.int32)
    lookup = np.empty(1 << 24, dtype=np.uint8)
    chunk = 1 << 16
    for start in range(0, 1 << 24, chunk):
        codes = np.arange(start, start + chunk, dtype=np.uint32)
        colors = np.stack(
            ((codes >> 16), ((codes >> 8) & 255), (codes & 255)), axis=-1
        ).astype(np.int32)
        distance = np.sum((colors[:, None, :] - palette) ** 2, axis=-1)
        lookup[start : start + chunk] = np.argmin(distance, axis=-1)
    _VIL_CLASS_LOOKUP = lookup
    return lookup


def _packed_rgb24(frames: np.ndarray) -> np.ndarray:
    packed = frames[..., 0].astype(np.uint32)
    packed <<= 16
    packed |= frames[..., 1].astype(np.uint32) << 8
    packed |= frames[..., 2].astype(np.uint32)
    return packed


def _exact_palette_classes(expected: np.ndarray) -> np.ndarray:
    """Exact RGB equality, with the first class winning duplicate colors.

    A compact packed-code search replaces eleven full RGB tensor comparisons.
    Unmatched colors remain -1; nearest-color classification is NOT used here.
    """
    palette = np.asarray(VIL_PALETTE_COLORS, dtype=np.uint8)
    codes = _packed_rgb24(palette)
    unique_codes, first_indices = np.unique(codes, return_index=True)
    packed = _packed_rgb24(expected)
    positions = np.searchsorted(unique_codes, packed)
    bounded = np.minimum(positions, len(unique_codes) - 1)
    matched = (positions < len(unique_codes)) & (unique_codes[bounded] == packed)
    classes = np.full(packed.shape, -1, dtype=np.int16)
    classes[matched] = first_indices[bounded[matched]]
    return classes


def _ordered_parallel_map(function: Any, items: Any, workers: int) -> Any:
    """Bound in-flight samples and retain canonical result order on completion."""
    if workers == 1:
        for item in items:
            yield function(item)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque[Any] = deque()
        try:
            for _ in range(workers):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                pending.append(pool.submit(function, item))
            while pending:
                yield pending.popleft().result()
                try:
                    item = next(iterator)
                except StopIteration:
                    continue
                pending.append(pool.submit(function, item))
        finally:
            for future in pending:
                future.cancel()


@dataclass(frozen=True)
class SourceArrays:
    ir069: np.ndarray
    ir107: np.ndarray
    vil: np.ndarray


@dataclass
class VerifiedSourceSnapshot:
    """Open, inventory-bound HDF5 objects shared by preflight and generation."""

    inventory_sha256: str
    acquisition_receipt_sha256: str
    source_manifest_sha256: str
    entries: dict[str, RawInventoryEntry]
    handles: dict[tuple[str, str], Any]
    descriptors: dict[str, int]


def _expected_dtype(modality: str) -> np.dtype[Any]:
    return np.dtype(np.uint8 if modality == "vil" else np.int16)


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(nested) for nested in value]
    return value


def _validated_selection_binding(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    binding = _plain_json(value)
    if not isinstance(binding, dict) or set(binding) != {
        "schema_version",
        "selection_sha256",
        "entry_sha256",
    }:
        raise GenerationError("Gate B selection binding has noncanonical fields")
    if binding["schema_version"] != GATE_B_SELECTION_BINDING_SCHEMA:
        raise GenerationError("Gate B selection binding has the wrong schema")
    for field in ("selection_sha256", "entry_sha256"):
        digest = binding[field]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or not set(digest).issubset(set("0123456789abcdef"))
        ):
            raise GenerationError(f"Gate B selection binding {field} is invalid")
    return binding


def _metadata_bytes(metadata: Mapping[str, Any]) -> bytes:
    """Return the sole canonical on-disk encoding for Task 434 Metadata."""

    return (
        json.dumps(_plain_json(metadata), indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _decode_hdf5_identifier(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8").rstrip("\x00")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8").rstrip("\x00")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"S", "U"}:
            return "".join(
                _decode_hdf5_identifier(item) for item in value.tolist()
            ).rstrip("\x00")
        return bytes(value.tolist()).decode("utf-8").rstrip("\x00")
    return str(value)


def _h5py_module() -> Any:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as error:
        raise GenerationError(
            "h5py is required for Gate B HDF5 readback; install requirements.txt "
            "or run on the approved generation environment"
        ) from error
    return h5py


def _local_source_path(dataset_root: Path, file_name: str) -> Path:
    relative = Path(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise GenerationError(f"unsafe manifest source path: {file_name!r}")
    root = Path(dataset_root)
    if root.is_symlink():
        raise GenerationError("dataset root must not be a symlink")
    try:
        canonical_root = root.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        raise GenerationError(f"dataset root is not traversable: {root}") from error
    if not canonical_root.is_dir():
        raise GenerationError(f"dataset root is not a directory: {root}")
    candidate = canonical_root / relative
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        raise GenerationError(f"missing local SEVIR HDF5 file: {candidate}") from error
    if resolved != candidate or not resolved.is_file():
        raise GenerationError(f"SEVIR source must be a real in-root file: {candidate}")
    return resolved


def _sha256_descriptor(descriptor: int) -> str:
    digest = hashlib.sha256()
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        block = os.read(descriptor, 1024 * 1024)
        if not block:
            break
        digest.update(block)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return digest.hexdigest()


def _parse_raw_inventory(
    inventory_path: Path,
    *,
    expected_sha256: str | None,
    expected_acquisition_receipt_sha256: str | None,
    expected_manifest_sha256: str,
    expected_files: set[str],
) -> tuple[str, str, dict[str, RawInventoryEntry]]:
    try:
        publication = verify_raw_inventory_publication(
            inventory_path,
            expected_sha256=expected_sha256,
            expected_acquisition_receipt_sha256=(
                expected_acquisition_receipt_sha256
            ),
            expected_manifest_sha256=expected_manifest_sha256,
            expected_files=expected_files,
        )
    except RawInventoryError as error:
        raise GenerationError(str(error)) from error
    return (
        publication.inventory_sha256,
        publication.acquisition_receipt_sha256,
        dict(publication.entries),
    )


@contextmanager
def open_verified_source_snapshot(
    candidates: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    dataset_root: Path,
    raw_inventory_path: Path,
    *,
    expected_inventory_sha256: str | None,
    expected_acquisition_receipt_sha256: str | None,
    source_manifest_sha256: str,
    h5py_module: Any | None = None,
) -> Any:
    """Verify Raw bytes, then keep the exact opened objects for the whole run."""

    requirements: dict[str, str] = {}
    for candidate in candidates:
        row = _plain_json(candidate)
        validate_candidate(row)
        for modality in MODALITIES:
            file_name = row["modalities"][modality]["file_name"]
            prior = requirements.setdefault(file_name, modality)
            if prior != modality:
                raise GenerationError("one Raw HDF5 path is assigned to multiple modalities")
    inventory_sha256, acquisition_receipt_sha256, entries = _parse_raw_inventory(
        raw_inventory_path,
        expected_sha256=expected_inventory_sha256,
        expected_acquisition_receipt_sha256=expected_acquisition_receipt_sha256,
        expected_manifest_sha256=source_manifest_sha256,
        expected_files=set(requirements),
    )
    h5py = h5py_module or _h5py_module()
    handles: dict[tuple[str, str], Any] = {}
    descriptors: dict[str, int] = {}
    try:
        for file_name in sorted(entries):
            entry = entries[file_name]
            local_path = _local_source_path(dataset_root, file_name)
            try:
                descriptor = os.open(local_path, os.O_RDONLY | os.O_NOFOLLOW)
            except OSError as error:
                raise GenerationError(f"cannot safely open Raw HDF5 object: {file_name}") from error
            descriptors[file_name] = descriptor
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != entry.bytes:
                raise GenerationError(f"Raw HDF5 size mismatch: {file_name}")
            if _sha256_descriptor(descriptor) != entry.sha256:
                raise GenerationError(f"Raw HDF5 SHA-256 mismatch: {file_name}")
            modality = requirements[file_name]
            # Production opens through the already-verified descriptor, so a
            # rename of the original path cannot switch later samples to a new
            # inode.  Test doubles receive the original path for portability.
            h5_path = local_path if h5py_module is not None else Path(f"/proc/self/fd/{descriptor}")
            try:
                handles[(modality, file_name)] = h5py.File(h5_path, "r")
            except OSError as error:
                raise GenerationError(f"cannot open inventoried HDF5 object: {file_name}") from error
        snapshot = VerifiedSourceSnapshot(
            inventory_sha256=inventory_sha256,
            acquisition_receipt_sha256=acquisition_receipt_sha256,
            source_manifest_sha256=source_manifest_sha256,
            entries=entries,
            handles=handles,
            descriptors=descriptors,
        )
        yield snapshot
        # Detect in-place mutation as well as path replacement.  The HDF5
        # handles above always refer to the inventoried inode; this final hash
        # ensures a successful run never certifies bytes that changed in place.
        for file_name, descriptor in descriptors.items():
            entry = entries[file_name]
            if os.fstat(descriptor).st_size != entry.bytes or _sha256_descriptor(descriptor) != entry.sha256:
                raise GenerationError(f"Raw HDF5 object changed during generation: {file_name}")
    finally:
        for handle in handles.values():
            close = getattr(handle, "close", None)
            if close is not None:
                close()
        for descriptor in descriptors.values():
            os.close(descriptor)


def scan_candidate_sources(
    candidates: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    dataset_root: Path,
    *,
    h5py_module: Any | None = None,
    snapshot: VerifiedSourceSnapshot | None = None,
) -> dict[str, int]:
    """Validate every selected HDF5 binding before writing any sample.

    Files are opened once per modality/object.  Dataset geometry/dtype/cardinality,
    every ``id[file_index]`` binding, and every referenced tensor are read before
    the first output directory is created.
    """

    if snapshot is not None and h5py_module is not None:
        raise GenerationError("snapshot and h5py_module are mutually exclusive")
    h5py = None if snapshot is not None else (h5py_module or _h5py_module())
    requirements: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for candidate in candidates:
        row = _plain_json(candidate)
        validate_candidate(row)
        for modality in MODALITIES:
            source = row["modalities"][modality]
            requirements.setdefault(
                (modality, source["file_name"]), []
            ).append((source["file_index"], row["event_id"]))

    bindings = 0
    for (modality, file_name), expected_ids in sorted(requirements.items()):
        if snapshot is not None:
            try:
                handle = snapshot.handles[(modality, file_name)]
            except KeyError as error:
                raise GenerationError(f"HDF5 object is absent from Raw snapshot: {file_name}") from error
            close_after = False
        else:
            local_path = _local_source_path(dataset_root, file_name)
            try:
                handle = h5py.File(local_path, "r")
            except OSError as error:
                raise GenerationError(f"cannot open SEVIR HDF5 file: {local_path}") from error
            close_after = True
        try:
            if "id" not in handle or modality not in handle:
                raise GenerationError(f"missing id/{modality} datasets in {file_name}")
            ids = handle["id"]
            tensor = handle[modality]
            expected_tail = (*EXPECTED_GEOMETRY[modality], FULL_EVENT_FRAMES)
            if len(tensor.shape) != 4 or tuple(tensor.shape[1:]) != expected_tail:
                raise GenerationError(
                    f"unexpected {modality} dataset shape in {file_name}: "
                    f"{tensor.shape}; expected (N, {expected_tail})"
                )
            if np.dtype(tensor.dtype) != _expected_dtype(modality):
                raise GenerationError(
                    f"unexpected {modality} dataset dtype in {file_name}: "
                    f"{tensor.dtype}; expected {_expected_dtype(modality)}"
                )
            if len(ids.shape) != 1 or ids.shape[0] != tensor.shape[0]:
                raise GenerationError(
                    f"id/{modality} dataset cardinality mismatch in {file_name}"
                )
            for file_index, event_id in expected_ids:
                if file_index >= tensor.shape[0]:
                    raise GenerationError(
                        f"out-of-range {modality} file_index in {file_name}: "
                        f"{file_index} >= {tensor.shape[0]}"
                    )
                observed_id = _decode_hdf5_identifier(ids[file_index])
                if observed_id != event_id:
                    raise GenerationError(
                        f"catalog/HDF5 event mismatch at {file_name}[{file_index}]: "
                        f"{event_id} != {observed_id}"
                    )
                try:
                    array = np.asarray(tensor[file_index])
                except Exception as error:
                    raise GenerationError(
                        f"cannot read {modality} tensor at {file_name}[{file_index}]"
                    ) from error
                if array.shape != expected_tail or array.dtype != _expected_dtype(modality):
                    raise GenerationError(
                        f"unexpected {modality} tensor identity at "
                        f"{file_name}[{file_index}]"
                    )
                bindings += 1
        finally:
            if close_after:
                close = getattr(handle, "close", None)
                if close is not None:
                    close()
    return {
        "candidate_count": len(candidates),
        "source_object_count": len(requirements),
        "verified_binding_count": bindings,
        "verified_tensor_count": bindings,
    }


def read_candidate_arrays(
    candidate: Mapping[str, Any],
    dataset_root: Path,
    *,
    h5py_module: Any | None = None,
    snapshot: VerifiedSourceSnapshot | None = None,
) -> SourceArrays:
    """Read and verify all three source tensors for one manifest candidate."""

    row = _plain_json(candidate)
    validate_candidate(row)
    if snapshot is not None and h5py_module is not None:
        raise GenerationError("snapshot and h5py_module are mutually exclusive")
    h5py = None if snapshot is not None else (h5py_module or _h5py_module())
    arrays: dict[str, np.ndarray] = {}
    for modality in MODALITIES:
        source = row["modalities"][modality]
        file_index = source["file_index"]
        file_name = source["file_name"]
        if snapshot is not None:
            try:
                handle = snapshot.handles[(modality, file_name)]
            except KeyError as error:
                raise GenerationError(f"HDF5 object is absent from Raw snapshot: {file_name}") from error
            close_after = False
        else:
            local_path = _local_source_path(dataset_root, file_name)
            try:
                handle = h5py.File(local_path, "r")
            except OSError as error:
                raise GenerationError(f"cannot open SEVIR HDF5 file: {local_path}") from error
            close_after = True
        try:
            if "id" not in handle or modality not in handle:
                raise GenerationError(
                    f"missing id/{modality} datasets in {source['file_name']}"
                )
            observed_id = _decode_hdf5_identifier(handle["id"][file_index])
            if observed_id != row["event_id"]:
                raise GenerationError(
                    f"catalog/HDF5 event mismatch at "
                    f"{source['file_name']}[{file_index}]: "
                    f"{row['event_id']} != {observed_id}"
                )
            try:
                array = np.asarray(handle[modality][file_index])
            except Exception as error:
                raise GenerationError(
                    f"cannot read {modality} tensor at {file_name}[{file_index}]"
                ) from error
        finally:
            if close_after:
                close = getattr(handle, "close", None)
                if close is not None:
                    close()
        expected_shape = (*EXPECTED_GEOMETRY[modality], FULL_EVENT_FRAMES)
        if array.shape != expected_shape:
            raise GenerationError(
                f"unexpected {modality} tensor shape: {array.shape} != {expected_shape}"
            )
        if array.dtype != _expected_dtype(modality):
            raise GenerationError(
                f"unexpected {modality} dtype: {array.dtype}; "
                f"expected {_expected_dtype(modality)}"
            )
        arrays[modality] = np.ascontiguousarray(array)
    return SourceArrays(ir069=arrays["ir069"], ir107=arrays["ir107"], vil=arrays["vil"])


def render_candidate(arrays: SourceArrays) -> tuple[np.ndarray, np.ndarray]:
    """Return RGB input and target frame stacks."""

    input_frames = compose_dual_ir_input(arrays.ir069, arrays.ir107)
    target_frames = render_vil_display_sequence(arrays.vil)
    _validate_rgb_frames(input_frames, width=INPUT_WIDTH, height=INPUT_HEIGHT, role="input")
    _validate_rgb_frames(
        target_frames, width=TARGET_WIDTH, height=TARGET_HEIGHT, role="target"
    )
    return input_frames, target_frames


def _validate_rgb_frames(
    frames: np.ndarray,
    *,
    width: int,
    height: int,
    role: str,
) -> None:
    expected = (FULL_EVENT_FRAMES, height, width, 3)
    if frames.shape != expected:
        raise GenerationError(f"{role} RGB frames have shape {frames.shape} != {expected}")
    if frames.dtype != np.uint8:
        raise GenerationError(f"{role} RGB frames must be uint8")
    if not frames.flags.c_contiguous:
        raise GenerationError(f"{role} RGB frames must be C-contiguous")


def encode_h264_video(frames: np.ndarray, output_path: Path) -> None:
    """Encode contiguous TxHxWx3 RGB frames as H.264/yuv420p MP4."""

    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise GenerationError("encode_h264_video expects TxHxWx3 uint8 frames")
    frames = np.ascontiguousarray(frames)
    height, width = frames.shape[1], frames.shape[2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(PLAYBACK_FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            input=frames.tobytes(),
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise GenerationError(
                result.stderr.decode("utf-8", errors="replace").strip()
                or "ffmpeg failed"
            )
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def _encode_h264_to_anonymous_file(frames: np.ndarray) -> Any:
    """Encode to an unlinked file and return its open binary handle.

    The file never has a mutable staging pathname. It can therefore be
    inspected and copied into an already-open sample directory without the
    pathname substitution window inherent in directory-level publication.
    """

    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise GenerationError("encode_h264_video expects TxHxWx3 uint8 frames")
    frames = np.ascontiguousarray(frames)
    height, width = frames.shape[1], frames.shape[2]
    handle = tempfile.TemporaryFile(mode="w+b", suffix=".mp4")
    descriptor = handle.fileno()
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(PLAYBACK_FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        f"/proc/self/fd/{descriptor}",
    ]
    try:
        result = subprocess.run(
            command,
            input=frames.tobytes(),
            capture_output=True,
            check=False,
            pass_fds=(descriptor,),
        )
        if result.returncode:
            raise GenerationError(
                result.stderr.decode("utf-8", errors="replace").strip()
                or "ffmpeg failed"
            )
        handle.flush()
        os.fsync(descriptor)
        handle.seek(0)
        return handle
    except Exception:
        handle.close()
        raise


def _ratio(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    return float(Fraction(value))


def probe_video(path: Path) -> dict[str, Any]:
    return _probe_video_reference(str(path), file_name=path.name)


def _probe_video_descriptor(descriptor: int, *, file_name: str) -> dict[str, Any]:
    return _probe_video_reference(
        f"/proc/self/fd/{descriptor}",
        file_name=file_name,
        pass_fds=(descriptor,),
    )


def _probe_video_reference(
    reference: str,
    *,
    file_name: str,
    pass_fds: tuple[int, ...] = (),
) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            reference,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        pass_fds=pass_fds,
    )
    if result.returncode:
        raise GenerationError(result.stderr.strip() or f"ffprobe failed for {file_name}")
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    video_streams = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    audio_streams = [
        stream for stream in streams if stream.get("codec_type") == "audio"
    ]
    if len(video_streams) != 1 or audio_streams:
        raise GenerationError(
            f"{file_name} must contain exactly one video stream and no audio"
        )
    stream = video_streams[0]
    frame_count_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frame_count = int(frame_count_text)
    except (TypeError, ValueError) as error:
        raise GenerationError(
            f"could not read decoded frame count for {file_name}"
        ) from error
    return {
        "file": file_name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _ratio(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
        "num_frames": frame_count,
        "duration_seconds": float(stream.get("duration", "nan")),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
    }


def decode_rgb_video(
    path: Path,
    *,
    width: int,
    height: int,
    num_frames: int,
) -> np.ndarray:
    """Decode exactly one video stream to a contiguous RGB frame stack."""

    return _decode_rgb_reference(
        str(path),
        display_name=str(path),
        width=width,
        height=height,
        num_frames=num_frames,
    )


def _decode_rgb_video_descriptor(
    descriptor: int,
    *,
    file_name: str,
    width: int,
    height: int,
    num_frames: int,
) -> np.ndarray:
    return _decode_rgb_reference(
        f"/proc/self/fd/{descriptor}",
        display_name=file_name,
        width=width,
        height=height,
        num_frames=num_frames,
        pass_fds=(descriptor,),
    )


def _decode_rgb_reference(
    reference: str,
    *,
    display_name: str,
    width: int,
    height: int,
    num_frames: int,
    pass_fds: tuple[int, ...] = (),
) -> np.ndarray:

    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            reference,
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=False,
        pass_fds=pass_fds,
    )
    if result.returncode:
        raise GenerationError(
            result.stderr.decode("utf-8", errors="replace").strip()
            or f"ffmpeg decode failed for {display_name}"
        )
    expected_bytes = num_frames * height * width * 3
    if len(result.stdout) != expected_bytes:
        raise GenerationError(
            f"decoded byte count mismatch for {display_name}: "
            f"{len(result.stdout)} != {expected_bytes}"
        )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        (num_frames, height, width, 3)
    )


def validate_decoded_equivalence(
    observed: np.ndarray,
    expected: np.ndarray,
    *,
    role: str,
) -> None:
    """Reject videos whose decoded pixels do not represent the rendered source.

    H.264/yuv420p is lossy, so the oracle uses bounded RGB error for the
    grayscale IR Input and palette-class agreement for the discrete VIL
    Target.  The per-frame bounds also catch frame reordering or replacement.
    """

    if observed.shape != expected.shape:
        raise GenerationError(
            f"{role} decoded frame shape differs from rendered source: "
            f"{observed.shape} != {expected.shape}"
        )
    delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
    frame_mae = np.mean(delta, axis=(1, 2, 3))

    def maximum_tile_mean(values: np.ndarray, tile_size: int = 32) -> float:
        maximum = 0.0
        for frame in values:
            for top in range(0, frame.shape[0], tile_size):
                for left in range(0, frame.shape[1], tile_size):
                    maximum = max(
                        maximum,
                        float(frame[top : top + tile_size, left : left + tile_size].mean()),
                    )
        return maximum

    # No pair of decoded frames may fit the expected sequence materially better
    # when exchanged.  The paired comparison tolerates compression noise and
    # exact duplicate source frames while detecting observable reordering.
    observed_small = observed[:, ::4, ::4].astype(np.int16)
    expected_small = expected[:, ::4, ::4].astype(np.int16)
    distance = np.empty((expected.shape[0], expected.shape[0]), dtype=np.float64)
    for observed_index in range(expected.shape[0]):
        distance[observed_index] = np.mean(
            np.abs(expected_small - observed_small[observed_index]), axis=(1, 2, 3)
        )
    for left in range(expected.shape[0]):
        for right in range(left + 1, expected.shape[0]):
            direct_error = distance[left, left] + distance[right, right]
            exchanged_error = distance[left, right] + distance[right, left]
            if exchanged_error + 0.50 < direct_error:
                raise GenerationError(
                    f"{role} decoded frames are temporally reordered at "
                    f"{left}/{right}"
                )
    if role == "input":
        per_frame_p99 = max(float(np.percentile(frame, 99)) for frame in delta)
        if (
            float(frame_mae.max()) > 4.0
            or per_frame_p99 > 12.0
            or maximum_tile_mean(delta) > 12.0
        ):
            raise GenerationError(
                "input decoded pixels differ from the rendered IR source"
            )
        return
    if role != "target":
        raise GenerationError(f"unknown decoded-equivalence role: {role}")

    expected_class = _exact_palette_classes(expected)
    if np.any(expected_class < 0):
        raise GenerationError("rendered VIL source contains a non-palette color")
    observed_class = _vil_class_lookup()[_packed_rgb24(observed)].astype(np.int16)
    agreement = expected_class == observed_class
    disagreement = ~agreement
    per_frame_agreement = np.mean(agreement, axis=(1, 2))
    if float(np.mean(agreement)) < 0.94 or float(per_frame_agreement.min()) < 0.90:
        raise GenerationError(
            "target decoded palette classes differ from the rendered VIL source"
        )
    if maximum_tile_mean(disagreement) > 0.15:
        raise GenerationError(
            "target decoded pixels contain a locally corrupted VIL palette region"
        )

    def dilate(mask: np.ndarray, radius: int = 2) -> np.ndarray:
        padded = np.pad(mask, radius, mode="constant", constant_values=False)
        expanded = np.zeros_like(mask)
        height, width = mask.shape
        for y_offset in range(2 * radius + 1):
            for x_offset in range(2 * radius + 1):
                expanded |= padded[
                    y_offset : y_offset + height,
                    x_offset : x_offset + width,
                ]
        return expanded

    for frame_index in range(expected_class.shape[0]):
        expected_foreground = expected_class[frame_index] != 0
        observed_foreground = observed_class[frame_index] != 0
        intersection = int(np.count_nonzero(expected_foreground & observed_foreground))
        expected_count = int(np.count_nonzero(expected_foreground))
        observed_count = int(np.count_nonzero(observed_foreground))
        union = expected_count + observed_count - intersection
        far_invented = int(
            np.count_nonzero(observed_foreground & ~dilate(expected_foreground))
        )
        if far_invented > 16:
            raise GenerationError(
                f"target decoded frame invents a visible VIL echo at frame {frame_index}"
            )
        if expected_count >= 4:
            recall = intersection / expected_count
            iou = intersection / max(1, union)
            if recall < 0.80 or iou < 0.70:
                raise GenerationError(
                    "target decoded frame loses or invents a visible VIL echo at "
                    f"frame {frame_index}"
                )
        for palette_index in np.unique(expected_class[frame_index]):
            if palette_index == 0:
                continue
            class_mask = expected_class[frame_index] == palette_index
            class_count = int(np.count_nonzero(class_mask))
            # A one-row synthetic stripe can be chroma-merged by mandatory
            # yuv420p even at lossless x264 settings.  Enforce class recall
            # only once the region is visibly two-dimensional; sparse-echo
            # presence itself is already protected by the foreground IoU.
            if class_count >= 512 and float(
                np.mean(observed_class[frame_index][class_mask] == palette_index)
            ) < 0.40:
                raise GenerationError(
                    "target decoded frame loses a visible VIL palette class at "
                    f"frame {frame_index}"
                )
    minimum_common_pixels = max(1, int(expected_class.size * 0.01))
    for palette_index in np.unique(expected_class):
        mask = expected_class == palette_index
        if int(np.count_nonzero(mask)) < minimum_common_pixels:
            continue
        if float(np.mean(observed_class[mask] == palette_index)) < 0.80:
            raise GenerationError(
                "target decoded pixels lose a common rendered VIL palette class"
            )
    if float(frame_mae.max()) > 12.0:
        raise GenerationError(
            "target decoded RGB error exceeds the rendered VIL source bound"
        )


def _logical_sections(
    candidate: Mapping[str, Any],
    raw_entries: Mapping[str, RawInventoryEntry],
    *,
    selection_binding: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    row = _plain_json(candidate)
    bound_entries: dict[str, RawInventoryEntry] = {}
    for modality in MODALITIES:
        file_name = row["modalities"][modality]["file_name"]
        try:
            raw_entry = raw_entries[file_name]
        except KeyError as error:
            raise GenerationError(
                f"metadata source is absent from verified Raw inventory: {file_name}"
            ) from error
        if raw_entry.file_name != file_name:
            raise GenerationError("verified Raw inventory file binding is inconsistent")
        bound_entries[modality] = raw_entry
    vil_entry = bound_entries["vil"]
    source = {
        "dataset": DATASET_NAME,
        "split": row["split"],
        "sample_id": f"{row['event_id']}:{row['spatial_id']}",
        "uri": vil_entry.versioned_raw_uri,
    }
    modality_bindings = {}
    for modality in MODALITIES:
        entry = dict(row["modalities"][modality])
        raw_entry = bound_entries[modality]
        entry["raw_uri"] = raw_entry.versioned_raw_uri
        entry["raw_sha256"] = raw_entry.sha256
        entry["raw_etag"] = raw_entry.raw_etag
        modality_bindings[modality] = entry
    optional = {
        "sevir_event_id": row["event_id"],
        "sevir_spatial_id": row["spatial_id"],
        "footprint_key": row["footprint_key"],
        "geospatial_bounds": row["bounds"],
        "source_footprints": row["source_footprints"],
        "modalities": modality_bindings,
    }
    # Validate the run's binding, but keep it solely in generation-result and
    # prepublication evidence. Canonical Metadata hashes every optional field;
    # a head-bound selection digest would change the identity of the same source.
    _validated_selection_binding(selection_binding)
    validate_model_visible_metadata(optional)
    return dict(TASK), source, optional


def build_metadata(
    candidate: Mapping[str, Any],
    *,
    input_probe: Mapping[str, Any],
    target_probe: Mapping[str, Any],
    commit: str,
    raw_entries: Mapping[str, RawInventoryEntry],
    selection_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("pipeline commit must be a full lowercase 40-character SHA")
    task, source, optional = _logical_sections(
        candidate,
        raw_entries,
        selection_binding=selection_binding,
    )
    media_keys = ("file", "width", "height", "fps", "num_frames")
    metadata = {
        "schema_version": "1.2",
        "sample_id": _plain_json(candidate)["sample_id"],
        "task": task,
        "source": source,
        "media": {
            "input": {key: input_probe[key] for key in media_keys},
            "target": {key: target_probe[key] for key in media_keys},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=metadata["sample_id"],
        expected_commit=commit,
        require_1_2=True,
    )
    validate_model_visible_metadata(metadata)
    return metadata


def _expected_metadata(
    candidate: Mapping[str, Any],
    *,
    commit: str,
    raw_entries: Mapping[str, RawInventoryEntry],
    selection_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return build_metadata(
        candidate,
        input_probe={
            "file": "input_video.mp4",
            "width": INPUT_WIDTH,
            "height": INPUT_HEIGHT,
            "fps": float(PLAYBACK_FPS),
            "num_frames": FULL_EVENT_FRAMES,
        },
        target_probe={
            "file": "target_video.mp4",
            "width": TARGET_WIDTH,
            "height": TARGET_HEIGHT,
            "fps": float(PLAYBACK_FPS),
            "num_frames": FULL_EVENT_FRAMES,
        },
        commit=commit,
        raw_entries=raw_entries,
        selection_binding=selection_binding,
    )


def _validate_probe(
    observed: Mapping[str, Any],
    *,
    role: str,
    width: int,
    height: int,
) -> None:
    if observed["file"] != f"{role}_video.mp4":
        raise GenerationError(f"{role} video filename is not canonical")
    if observed["width"] != width or observed["height"] != height:
        raise GenerationError(f"{role} video dimensions are wrong: {observed}")
    if abs(float(observed["fps"]) - float(PLAYBACK_FPS)) > 1e-9:
        raise GenerationError(f"{role} video FPS is wrong: {observed['fps']}")
    duration = float(observed.get("duration_seconds", "nan"))
    expected_duration = FULL_EVENT_FRAMES / PLAYBACK_FPS
    if not math.isfinite(duration) or abs(duration - expected_duration) > 1e-4:
        raise GenerationError(f"{role} video duration is wrong: {duration}")
    if observed["num_frames"] != FULL_EVENT_FRAMES:
        raise GenerationError(f"{role} video frame count is wrong")
    if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
        raise GenerationError(f"{role} video must be H.264/yuv420p")


def _same_inode(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _read_descriptor(descriptor: int) -> bytes:
    chunks: list[bytes] = []
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        block = os.read(descriptor, 1024 * 1024)
        if not block:
            break
        chunks.append(block)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return b"".join(chunks)


def _descriptor_sha256(descriptor: int) -> str:
    return hashlib.sha256(_read_descriptor(descriptor)).hexdigest()


def _assert_path_identity(path: Path, descriptor: int, *, role: str) -> None:
    try:
        path_stat = os.stat(path, follow_symlinks=False)
        descriptor_stat = os.fstat(descriptor)
    except OSError as error:
        raise GenerationError(f"{role} path cannot be revalidated") from error
    if not _same_inode(path_stat, descriptor_stat):
        raise GenerationError(f"{role} path changed during publication")


def _assert_directory_entry(
    parent_descriptor: int,
    name: str,
    directory_descriptor: int,
) -> None:
    try:
        entry = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
        opened = os.fstat(directory_descriptor)
    except OSError as error:
        raise GenerationError("sample directory entry changed during publication") from error
    if not stat.S_ISDIR(entry.st_mode) or not _same_inode(entry, opened):
        raise GenerationError("sample directory entry changed during publication")


def _assert_file_entry(
    directory_descriptor: int,
    name: str,
    file_descriptor: int,
) -> None:
    try:
        entry = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        opened = os.fstat(file_descriptor)
    except OSError as error:
        raise GenerationError(f"sample file entry changed during publication: {name}") from error
    if (
        not stat.S_ISREG(entry.st_mode)
        or entry.st_size <= 0
        or not _same_inode(entry, opened)
    ):
        raise GenerationError(f"sample file entry changed during publication: {name}")


def _open_sample_file(directory_descriptor: int, name: str) -> int:
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_descriptor,
        )
    except OSError as error:
        raise GenerationError(f"cannot safely open required sample file: {name}") from error
    try:
        _assert_file_entry(directory_descriptor, name, descriptor)
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _create_bytes_exclusive(
    directory_descriptor: int,
    name: str,
    payload: bytes,
) -> int:
    try:
        descriptor = os.open(
            name,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o644,
            dir_fd=directory_descriptor,
        )
    except OSError as error:
        raise GenerationError(f"refusing to replace sample file: {name}") from error
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise GenerationError(f"short write while creating sample file: {name}")
            view = view[written:]
        os.fsync(descriptor)
        os.lseek(descriptor, 0, os.SEEK_SET)
        _assert_file_entry(directory_descriptor, name, descriptor)
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _copy_descriptor_exclusive(
    source_descriptor: int,
    directory_descriptor: int,
    name: str,
) -> int:
    try:
        descriptor = os.open(
            name,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o644,
            dir_fd=directory_descriptor,
        )
    except OSError as error:
        raise GenerationError(f"refusing to replace sample file: {name}") from error
    try:
        os.lseek(source_descriptor, 0, os.SEEK_SET)
        while True:
            block = os.read(source_descriptor, 1024 * 1024)
            if not block:
                break
            view = memoryview(block)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise GenerationError(
                        f"short write while creating sample file: {name}"
                    )
                view = view[written:]
        os.fsync(descriptor)
        os.lseek(source_descriptor, 0, os.SEEK_SET)
        os.lseek(descriptor, 0, os.SEEK_SET)
        if _descriptor_sha256(source_descriptor) != _descriptor_sha256(descriptor):
            raise GenerationError(f"sample file copy digest mismatch: {name}")
        _assert_file_entry(directory_descriptor, name, descriptor)
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _validate_media_descriptors(
    descriptors: Mapping[str, int],
    *,
    expected_input_frames: np.ndarray | None,
    expected_target_frames: np.ndarray | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    input_probe = _probe_video_descriptor(
        descriptors["input_video.mp4"], file_name="input_video.mp4"
    )
    target_probe = _probe_video_descriptor(
        descriptors["target_video.mp4"], file_name="target_video.mp4"
    )
    _validate_probe(input_probe, role="input", width=INPUT_WIDTH, height=INPUT_HEIGHT)
    _validate_probe(target_probe, role="target", width=TARGET_WIDTH, height=TARGET_HEIGHT)
    if (expected_input_frames is None) != (expected_target_frames is None):
        raise GenerationError("both rendered Input and Target frames are required")
    if expected_input_frames is not None and expected_target_frames is not None:
        _validate_rgb_frames(
            expected_input_frames,
            width=INPUT_WIDTH,
            height=INPUT_HEIGHT,
            role="input",
        )
        _validate_rgb_frames(
            expected_target_frames,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            role="target",
        )
        decoded_input = _decode_rgb_video_descriptor(
            descriptors["input_video.mp4"],
            file_name="input_video.mp4",
            width=INPUT_WIDTH,
            height=INPUT_HEIGHT,
            num_frames=FULL_EVENT_FRAMES,
        )
        decoded_target = _decode_rgb_video_descriptor(
            descriptors["target_video.mp4"],
            file_name="target_video.mp4",
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            num_frames=FULL_EVENT_FRAMES,
        )
        validate_decoded_equivalence(decoded_input, expected_input_frames, role="input")
        validate_decoded_equivalence(decoded_target, expected_target_frames, role="target")
    return input_probe, target_probe


def _validate_open_sample_directory(
    directory_descriptor: int,
    *,
    directory_name: str,
    expected_commit: str,
    expected_sample_id: str | None,
    expected_input_frames: np.ndarray | None,
    expected_target_frames: np.ndarray | None,
    expected_metadata: Mapping[str, Any] | None,
    expected_media_sha256: Mapping[str, str] | None = None,
    held_descriptors: Mapping[str, int] | None = None,
    observed_file_inventory: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    names = set(os.listdir(directory_descriptor))
    if names != REQUIRED_SAMPLE_FILES:
        raise GenerationError(f"four-file contract mismatch: {sorted(names)}")
    owns_descriptors = held_descriptors is None
    descriptors: dict[str, int] = {}
    if owns_descriptors:
        try:
            for name in sorted(names):
                descriptors[name] = _open_sample_file(directory_descriptor, name)
        except Exception:
            for descriptor in descriptors.values():
                os.close(descriptor)
            raise
    else:
        descriptors = dict(held_descriptors)
    if set(descriptors) != REQUIRED_SAMPLE_FILES:
        if owns_descriptors:
            for descriptor in descriptors.values():
                os.close(descriptor)
        raise GenerationError("held descriptors do not match the four-file contract")
    try:
        initial_hashes: dict[str, str] = {}
        for name, descriptor in descriptors.items():
            _assert_file_entry(directory_descriptor, name, descriptor)
            initial_hashes[name] = _descriptor_sha256(descriptor)
        if expected_media_sha256 is not None:
            if set(expected_media_sha256) != {"input_video.mp4", "target_video.mp4"}:
                raise GenerationError("expected media digest set is not exact")
            for name, expected_digest in expected_media_sha256.items():
                if initial_hashes[name] != expected_digest:
                    raise GenerationError(
                        f"existing {name} is not byte-identical to deterministic output"
                    )
        metadata_bytes = _read_descriptor(descriptors["metadata.json"])
        try:
            metadata = json.loads(metadata_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise GenerationError("metadata.json is not valid UTF-8 JSON") from error
        if metadata_bytes != _metadata_bytes(metadata):
            raise GenerationError("metadata.json is not in the exact canonical encoding")
        validate_metadata(
            metadata,
            sample_id=expected_sample_id or directory_name,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        try:
            prompt = _read_descriptor(descriptors["prompt.txt"]).decode("utf-8")
        except UnicodeDecodeError as error:
            raise GenerationError("prompt.txt is not UTF-8") from error
        if prompt != PROMPT.rstrip() + "\n":
            raise GenerationError("prompt.txt does not match the frozen prompt")
        input_probe, target_probe = _validate_media_descriptors(
            descriptors,
            expected_input_frames=expected_input_frames,
            expected_target_frames=expected_target_frames,
        )
        for role, observed in (("input", input_probe), ("target", target_probe)):
            declared = metadata["media"][role]
            for key in ("file", "width", "height", "fps", "num_frames"):
                if observed[key] != declared[key]:
                    raise GenerationError(f"{role} {key} differs from metadata")
        validate_model_visible_metadata(metadata)
        optional = metadata.get("optional")
        if isinstance(optional, Mapping) and "gate_b_selection" in optional:
            raise GenerationError("selection provenance must remain outside sample identity")
        if expected_metadata is not None and metadata != _plain_json(expected_metadata):
            raise GenerationError("metadata.json differs from the exact expected metadata")
        if expected_metadata is not None and metadata_bytes != _metadata_bytes(
            expected_metadata
        ):
            raise GenerationError("metadata.json bytes differ from exact expected metadata")
        for name, descriptor in descriptors.items():
            _assert_file_entry(directory_descriptor, name, descriptor)
            if _descriptor_sha256(descriptor) != initial_hashes[name]:
                raise GenerationError(f"sample file changed during validation: {name}")
        if observed_file_inventory is not None:
            observed_file_inventory.clear()
            observed_file_inventory.update(
                {
                    name: {
                        "bytes": os.fstat(descriptor).st_size,
                        "sha256": initial_hashes[name],
                    }
                    for name, descriptor in descriptors.items()
                }
            )
        return metadata
    finally:
        if owns_descriptors:
            for descriptor in descriptors.values():
                os.close(descriptor)


def validate_sample_directory(
    directory: Path,
    *,
    expected_commit: str,
    expected_sample_id: str | None = None,
    expected_input_frames: np.ndarray | None = None,
    expected_target_frames: np.ndarray | None = None,
    expected_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    directory = Path(directory)
    if directory.name in {"", ".", ".."}:
        raise GenerationError("sample directory must have a canonical basename")
    parent = directory.parent
    parent_descriptor: int | None = None
    try:
        parent_descriptor = os.open(
            parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
        directory_descriptor = os.open(
            directory.name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent_descriptor,
        )
    except OSError as error:
        if parent_descriptor is not None:
            os.close(parent_descriptor)
        raise GenerationError("sample directory must be a real directory") from error
    try:
        _assert_directory_entry(parent_descriptor, directory.name, directory_descriptor)
        metadata = _validate_open_sample_directory(
            directory_descriptor,
            directory_name=directory.name,
            expected_commit=expected_commit,
            expected_sample_id=expected_sample_id,
            expected_input_frames=expected_input_frames,
            expected_target_frames=expected_target_frames,
            expected_metadata=expected_metadata,
        )
        _assert_directory_entry(parent_descriptor, directory.name, directory_descriptor)
        return metadata
    finally:
        os.close(directory_descriptor)
        os.close(parent_descriptor)


def write_rendered_sample(
    candidate: Mapping[str, Any],
    input_frames: np.ndarray,
    target_frames: np.ndarray,
    output_root: Path,
    *,
    commit: str,
    raw_entries: Mapping[str, RawInventoryEntry],
    selection_binding: Mapping[str, Any] | None = None,
    observed_file_inventory: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, Path]:
    row = _plain_json(candidate)
    validate_candidate(row)
    _validate_rgb_frames(input_frames, width=INPUT_WIDTH, height=INPUT_HEIGHT, role="input")
    _validate_rgb_frames(target_frames, width=TARGET_WIDTH, height=TARGET_HEIGHT, role="target")
    expected_metadata = _expected_metadata(
        row,
        commit=commit,
        raw_entries=raw_entries,
        selection_binding=selection_binding,
    )
    destination = output_root / row["sample_id"]
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise GenerationError("output root must be a real directory") from error
    try:
        root_descriptor = os.open(
            output_root,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
    except OSError as error:
        raise GenerationError("output root must be a real directory") from error
    try:
        _assert_path_identity(output_root, root_descriptor, role="output root")
        try:
            os.mkdir(row["sample_id"], mode=0o700, dir_fd=root_descriptor)
            created = True
        except FileExistsError:
            created = False
        except OSError as error:
            raise GenerationError("cannot exclusively create sample directory") from error
        try:
            directory_descriptor = os.open(
                row["sample_id"],
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=root_descriptor,
            )
        except OSError as error:
            raise GenerationError("sample destination is not a real directory") from error
        try:
            _assert_directory_entry(
                root_descriptor, row["sample_id"], directory_descriptor
            )
            if not created:
                existing_names = set(os.listdir(directory_descriptor))
                if "metadata.json" not in existing_names:
                    raise GenerationError(
                        "incomplete sample directory has no metadata commit marker; "
                        "refusing resume"
                    )
                expected_input = _encode_h264_to_anonymous_file(input_frames)
                try:
                    expected_target = _encode_h264_to_anonymous_file(target_frames)
                    try:
                        expected_media_sha256 = {
                            "input_video.mp4": _descriptor_sha256(
                                expected_input.fileno()
                            ),
                            "target_video.mp4": _descriptor_sha256(
                                expected_target.fileno()
                            ),
                        }
                        _validate_open_sample_directory(
                            directory_descriptor,
                            directory_name=row["sample_id"],
                            expected_commit=commit,
                            expected_sample_id=row["sample_id"],
                            expected_input_frames=input_frames,
                            expected_target_frames=target_frames,
                            expected_metadata=expected_metadata,
                            expected_media_sha256=expected_media_sha256,
                            observed_file_inventory=observed_file_inventory,
                        )
                    finally:
                        expected_target.close()
                finally:
                    expected_input.close()
                _assert_directory_entry(
                    root_descriptor, row["sample_id"], directory_descriptor
                )
                _assert_path_identity(output_root, root_descriptor, role="output root")
                return "skipped", destination

            descriptors: dict[str, int] = {}
            input_encoded = _encode_h264_to_anonymous_file(input_frames)
            try:
                target_encoded = _encode_h264_to_anonymous_file(target_frames)
                try:
                    for sample_name, encoded in (
                        ("input_video.mp4", input_encoded),
                        ("target_video.mp4", target_encoded),
                    ):
                        _assert_directory_entry(
                            root_descriptor, row["sample_id"], directory_descriptor
                        )
                        descriptors[sample_name] = _copy_descriptor_exclusive(
                            encoded.fileno(), directory_descriptor, sample_name
                        )
                    _assert_directory_entry(
                        root_descriptor, row["sample_id"], directory_descriptor
                    )
                    descriptors["prompt.txt"] = _create_bytes_exclusive(
                        directory_descriptor,
                        "prompt.txt",
                        (PROMPT.rstrip() + "\n").encode("utf-8"),
                    )
                    input_probe, target_probe = _validate_media_descriptors(
                        descriptors,
                        expected_input_frames=input_frames,
                        expected_target_frames=target_frames,
                    )
                    metadata = build_metadata(
                        row,
                        input_probe=input_probe,
                        target_probe=target_probe,
                        commit=commit,
                        raw_entries=raw_entries,
                        selection_binding=selection_binding,
                    )
                    if metadata != expected_metadata:
                        raise GenerationError(
                            "generated metadata differs from exact expected metadata"
                        )
                    for name, descriptor in descriptors.items():
                        _assert_file_entry(directory_descriptor, name, descriptor)
                    if set(os.listdir(directory_descriptor)) != {
                        "input_video.mp4",
                        "target_video.mp4",
                        "prompt.txt",
                    }:
                        raise GenerationError(
                            "pre-commit sample directory contains unexpected entries"
                        )
                    _assert_directory_entry(
                        root_descriptor, row["sample_id"], directory_descriptor
                    )
                    _assert_path_identity(output_root, root_descriptor, role="output root")
                    # Persist the three payload directory entries before the
                    # commit marker can itself become durable.
                    os.fsync(directory_descriptor)

                    # metadata.json is the sole commit marker. It is created
                    # only after the other three held files pass semantic and
                    # inode checks, and it is never replaced.
                    descriptors["metadata.json"] = _create_bytes_exclusive(
                        directory_descriptor,
                        "metadata.json",
                        _metadata_bytes(metadata),
                    )
                    os.fsync(directory_descriptor)
                    _validate_open_sample_directory(
                        directory_descriptor,
                        directory_name=row["sample_id"],
                        expected_commit=commit,
                        expected_sample_id=row["sample_id"],
                        expected_input_frames=input_frames,
                        expected_target_frames=target_frames,
                        expected_metadata=expected_metadata,
                        held_descriptors=descriptors,
                        observed_file_inventory=observed_file_inventory,
                    )
                    _assert_directory_entry(
                        root_descriptor, row["sample_id"], directory_descriptor
                    )
                    _assert_path_identity(output_root, root_descriptor, role="output root")
                    os.fsync(root_descriptor)
                finally:
                    target_encoded.close()
            finally:
                input_encoded.close()
            return "written", destination
        finally:
            for descriptor in locals().get("descriptors", {}).values():
                os.close(descriptor)
            os.close(directory_descriptor)
    finally:
        os.close(root_descriptor)


def _select_candidates(
    candidates: tuple[Mapping[str, Any], ...],
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> list[Mapping[str, Any]]:
    if num_samples is not None and num_samples < 0:
        raise GenerationError("num_samples must be non-negative")
    if num_samples is not None and ordinals is not None:
        raise GenerationError("num_samples and ordinals are mutually exclusive")
    if ordinals is None:
        return list(candidates if num_samples is None else candidates[:num_samples])
    if len(set(ordinals)) != len(ordinals) or any(value < 0 for value in ordinals):
        raise GenerationError("ordinals must be unique non-negative integers")
    by_ordinal = {_plain_json(row)["ordinal"]: row for row in candidates}
    missing = sorted(set(ordinals) - set(by_ordinal))
    if missing:
        raise GenerationError(f"unknown ordinals: {missing}")
    return [by_ordinal[value] for value in ordinals]


def _resolve_gate_b_selection(
    selection_path: Path,
    candidates: tuple[Mapping[str, Any], ...],
    *,
    expected_selection_sha256: str,
    pipeline_commit: str,
    source_manifest_sha256: str,
    render_contract_sha256: str,
    raw_acquisition_receipt_sha256: str | None,
    raw_inventory_sha256: str | None,
) -> tuple[list[Mapping[str, Any]], dict[int, dict[str, Any]], str]:
    """Verify one committed selector artifact and bind its exact entries."""

    if raw_acquisition_receipt_sha256 is None or raw_inventory_sha256 is None:
        raise GenerationError(
            "Gate B selection requires frozen Raw acquisition and inventory digests"
        )
    if (
        not isinstance(expected_selection_sha256, str)
        or len(expected_selection_sha256) != 64
        or not set(expected_selection_sha256).issubset(set("0123456789abcdef"))
    ):
        raise GenerationError("expected Gate B selection SHA-256 is invalid")
    # Local import avoids a module cycle: selection reuses the verified Raw
    # snapshot/preflight implementation from this module.
    from .selection import (
        SelectionError,
        selection_entry_sha256,
        selection_payload_sha256,
        verify_selection_publication,
    )

    try:
        payload = verify_selection_publication(
            selection_path,
            expected_selection_sha256=expected_selection_sha256,
            expected_source_manifest_sha256=source_manifest_sha256,
            expected_raw_acquisition_receipt_sha256=(
                raw_acquisition_receipt_sha256
            ),
            expected_raw_inventory_sha256=raw_inventory_sha256,
            expected_pipeline_commit=pipeline_commit,
            expected_render_contract_sha256=render_contract_sha256,
        )
        selection_sha256 = selection_payload_sha256(payload)
    except (OSError, SelectionError, TypeError, ValueError) as error:
        raise GenerationError(f"invalid committed Gate B selection: {error}") from error
    if selection_sha256 != expected_selection_sha256:
        raise GenerationError("Gate B selection digest changed after verification")

    by_ordinal = {_plain_json(row)["ordinal"]: row for row in candidates}
    event_counts: dict[str, int] = {}
    for candidate in candidates:
        event_id = str(_plain_json(candidate)["event_id"])
        event_counts[event_id] = event_counts.get(event_id, 0) + 1
    selected: list[Mapping[str, Any]] = []
    bindings: dict[int, dict[str, Any]] = {}
    for entry in payload["entries"]:
        ordinal = entry["ordinal"]
        try:
            candidate = by_ordinal[ordinal]
        except KeyError as error:
            raise GenerationError(
                f"Gate B selection names unknown ordinal {ordinal}"
            ) from error
        row = _plain_json(candidate)
        expected_identity = {
            "sample_id": row["sample_id"],
            "event_id": row["event_id"],
            "spatial_id": row["spatial_id"],
            "split": row["split"],
            "source_times_utc": {
                modality: row["modalities"][modality]["time_utc"]
                for modality in MODALITIES
            },
            "accepted_event_footprint_count": event_counts[row["event_id"]],
        }
        if any(entry[key] != value for key, value in expected_identity.items()):
            raise GenerationError(
                f"Gate B selection entry disagrees with manifest ordinal {ordinal}"
            )
        bindings[ordinal] = {
            "schema_version": GATE_B_SELECTION_BINDING_SCHEMA,
            "selection_sha256": selection_sha256,
            "entry_sha256": selection_entry_sha256(entry),
        }
        selected.append(candidate)
    if len(selected) != 8 or len(bindings) != 8:
        raise GenerationError("Gate B selection must resolve to exactly eight candidates")
    return selected, bindings, selection_sha256


def generate_from_manifest_publication(
    manifest_path: Path,
    audit_path: Path,
    dataset_root: Path,
    output_root: Path,
    raw_inventory_path: Path,
    *,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    selection_path: Path | None = None,
    expected_selection_sha256: str | None = None,
    full_generation: bool = False,
    workers: int = 1,
    require_frozen_catalog: bool = True,
    expected_raw_inventory_sha256: str | None = FROZEN_RAW_INVENTORY_SHA256,
    expected_acquisition_receipt_sha256: str | None = (
        FROZEN_RAW_ACQUISITION_RECEIPT_SHA256
    ),
    h5py_module: Any | None = None,
) -> dict[str, Any]:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise GenerationError("workers must be a positive integer")
    if require_frozen_catalog:
        if selection_path is not None and full_generation:
            raise GenerationError(
                "committed Gate B selection and formal Full are mutually exclusive"
            )
        if ordinals is not None:
            raise GenerationError("formal generation cannot use bare ordinals")
        if full_generation and num_samples is not None:
            raise GenerationError("full_generation and num_samples are mutually exclusive")
    elif full_generation:
        raise GenerationError("full_generation is reserved for the frozen formal catalog")
    publication = verify_manifest_publication(
        manifest_path,
        audit_path,
        require_frozen_catalog=require_frozen_catalog,
    )
    if selection_path is not None and (num_samples is not None or ordinals is not None):
        raise GenerationError(
            "committed Gate B selection, num_samples, and ordinals are mutually exclusive"
        )
    if selection_path is None and expected_selection_sha256 is not None:
        raise GenerationError("Gate B selection digest was provided without a selection")
    selection_bindings: dict[int, dict[str, Any]] = {}
    selection_sha256: str | None = None
    if selection_path is None:
        selected = _select_candidates(
            publication.candidates,
            num_samples=num_samples,
            ordinals=ordinals,
        )
    else:
        if expected_selection_sha256 is None:
            raise GenerationError(
                "committed Gate B selection requires its reviewed SHA-256"
            )
        selected, selection_bindings, selection_sha256 = _resolve_gate_b_selection(
            selection_path,
            publication.candidates,
            expected_selection_sha256=expected_selection_sha256,
            pipeline_commit=commit,
            source_manifest_sha256=publication.audit["manifest_sha256"],
            render_contract_sha256=publication.render_contract_sha256,
            raw_acquisition_receipt_sha256=(
                expected_acquisition_receipt_sha256
            ),
            raw_inventory_sha256=expected_raw_inventory_sha256,
        )
    # Gate B and Full use one population contract.  Even a representative
    # Validation request must prove the complete catalog publication against
    # the downloaded HDF5 datasets before writing its first sample.
    with open_verified_source_snapshot(
        publication.candidates,
        dataset_root,
        raw_inventory_path,
        expected_inventory_sha256=expected_raw_inventory_sha256,
        expected_acquisition_receipt_sha256=expected_acquisition_receipt_sha256,
        source_manifest_sha256=publication.audit["manifest_sha256"],
        h5py_module=h5py_module,
    ) as snapshot:
        source_preflight = scan_candidate_sources(
            publication.candidates, dataset_root, snapshot=snapshot
        )
        written = 0
        skipped = 0
        sample_ids: list[str] = []
        output_inventory: list[dict[str, Any]] = []
        def materialize(candidate: Mapping[str, Any]) -> Any:
            arrays = read_candidate_arrays(candidate, dataset_root, snapshot=snapshot)
            input_frames, target_frames = render_candidate(arrays)
            sample_inventory: dict[str, dict[str, Any]] = {}
            status, destination = write_rendered_sample(
                candidate,
                input_frames,
                target_frames,
                output_root,
                commit=commit,
                raw_entries=snapshot.entries,
                selection_binding=selection_bindings.get(candidate["ordinal"]),
                observed_file_inventory=sample_inventory,
            )
            if set(sample_inventory) != REQUIRED_SAMPLE_FILES:
                raise GenerationError(
                    "sample validation did not return the exact four-file inventory"
                )
            return candidate, status, destination, sample_inventory

        if workers > 1:
            _vil_class_lookup()  # Populate the immutable shared lookup before threads.
        for candidate, status, destination, sample_inventory in _ordered_parallel_map(
            materialize, selected, workers
        ):
            for file_name, identity in sample_inventory.items():
                output_inventory.append(
                    {
                        "relative_key": f"{destination.name}/{file_name}",
                        "bytes": identity["bytes"],
                        "sha256": identity["sha256"],
                    }
                )
            written += int(status == "written")
            skipped += int(status == "skipped")
            sample_ids.append(destination.name)
        raw_inventory_sha256 = snapshot.inventory_sha256
        acquisition_receipt_sha256 = snapshot.acquisition_receipt_sha256
    output_inventory.sort(key=lambda item: item["relative_key"].encode("utf-8"))
    output_inventory_sha256 = hashlib.sha256(
        json.dumps(
            output_inventory,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    result = {
        "task": TASK,
        "candidate_count": len(selected),
        "written": written,
        "skipped": skipped,
        "failed": 0,
        "source_preflight": source_preflight,
        "sample_ids": sorted(sample_ids),
        "manifest_sha256": publication.audit["manifest_sha256"],
        "render_contract_sha256": publication.render_contract_sha256,
        "raw_inventory_sha256": raw_inventory_sha256,
        "acquisition_receipt_sha256": acquisition_receipt_sha256,
        "output_inventory": output_inventory,
        "output_inventory_sha256": output_inventory_sha256,
    }
    if selection_sha256 is not None:
        result["gate_b_selection_sha256"] = selection_sha256
        result["gate_b_selection_entry_sha256"] = {
            candidate["sample_id"]: selection_bindings[candidate["ordinal"]][
                "entry_sha256"
            ]
            for candidate in selected
        }
    return result
