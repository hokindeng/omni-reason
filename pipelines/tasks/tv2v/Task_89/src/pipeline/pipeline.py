"""Task_89 paired-piano-performance-to-scrolling-score Raw-to-Final pipeline."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import boto3
import cv2
import numpy as np
import pretty_midi
from boto3.s3.transfer import TransferConfig
from botocore.config import Config as BotoConfig

from core import (TaskSample, compute_sample_fingerprint, publish_sample, resolve_clean_commit,
                  sample_exists, validate_sample, video_metadata, write_sample)
from . import config as defaults


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def video_duration(source: str | Path) -> float:
    for _attempt in range(defaults.VIDEO_PROBE_ATTEMPTS):
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=duration",
                 "-of", "default=nw=1:nk=1", str(source)],
                check=True,
                capture_output=True,
                text=True,
                timeout=defaults.VIDEO_PROBE_TIMEOUT_SECONDS,
            )
            duration = float(result.stdout.strip())
            if duration <= 0:
                raise ValueError("video stream duration must be positive")
            return duration
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            pass
    raise RuntimeError(
        "video duration probe failed after "
        f"{defaults.VIDEO_PROBE_ATTEMPTS} bounded attempts"
    ) from None


def metadata_duration_seconds(value: str) -> float:
    """Parse PianoVAM's pandas-style `N days HH:MM:SS.fraction` duration."""
    days_text, separator, clock = value.partition(" days ")
    if not separator:
        raise ValueError(f"unsupported PianoVAM duration: {value!r}")
    hour, minute, second_text = clock.split(":")
    second_parts = second_text.split(".")
    seconds = float(".".join(second_parts[:2]))
    return int(days_text) * 86400 + int(hour) * 3600 + int(minute) * 60 + seconds


def render_performance(source: str | Path, output: Path, start: float,
                       duration: float, frame_count: int) -> None:
    video_filter = (
        f"fps={defaults.FPS},scale={defaults.WIDTH}:{defaults.HEIGHT}:"
        "force_original_aspect_ratio=decrease,"
        f"pad={defaults.WIDTH}:{defaults.HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
    )
    run([
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.6f}", "-i", str(source),
        "-t", f"{duration:.6f}", "-vf", video_filter,
        "-frames:v", str(frame_count), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ])


def render_score(midi: pretty_midi.PrettyMIDI, output: Path, start: float,
                 frame_count: int) -> int:
    notes = [note for instrument in midi.instruments if not instrument.is_drum
             for note in instrument.notes
             if note.end >= start and note.start <= start + frame_count / defaults.FPS
             + defaults.LOOKAHEAD_SECONDS]
    # A retained shared-duration window may legitimately contain a rest. Preserve it as an
    # empty score-roll video instead of dropping or misrepresenting the paired observation.
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{defaults.WIDTH}x{defaults.HEIGHT}", "-r", str(defaults.FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("failed to open ffmpeg stdin")
    key_min, key_max = 21, 108
    play_y = defaults.HEIGHT - 88
    keybed_top = play_y + 4
    black_key_classes = {1, 3, 6, 8, 10}

    def key_x(key: int) -> int:
        return round((key - key_min) / (key_max - key_min + 1) * defaults.WIDTH)

    for frame_index in range(frame_count):
        now = start + frame_index / defaults.FPS
        frame = np.zeros((defaults.HEIGHT, defaults.WIDTH, 3), dtype=np.uint8)
        frame[:, :, :] = (28, 18, 12)
        cv2.line(frame, (0, play_y), (defaults.WIDTH, play_y), (79, 213, 255), 3,
                 cv2.LINE_AA)
        # Keep the target unmistakably a piano roll: use a high-contrast white keybed
        # beneath the play line, then overlay the chromatic black-key pattern.  The
        # equal-width MIDI pitch cells intentionally share the note-bar x coordinates.
        cv2.rectangle(frame, (0, keybed_top), (defaults.WIDTH, defaults.HEIGHT),
                      (244, 244, 244), -1)
        for key in range(key_min, key_max + 1):
            x0, x1 = key_x(key), key_x(key + 1)
            if key % 12 in black_key_classes:
                cv2.rectangle(frame, (x0, keybed_top), (x1, keybed_top + 48),
                              (24, 24, 24), -1)
            else:
                cv2.line(frame, (x0, keybed_top), (x0, defaults.HEIGHT),
                         (170, 170, 170), 1, cv2.LINE_AA)
        for note in notes:
            if note.end < now or note.start > now + defaults.LOOKAHEAD_SECONDS:
                continue
            x0 = key_x(note.pitch)
            x1 = max(x0 + 4, round((note.pitch - key_min + 0.82)
                                   / (key_max - key_min + 1) * defaults.WIDTH))
            y1 = round(play_y - (note.start - now) / defaults.LOOKAHEAD_SECONDS
                       * (play_y - 30))
            y0 = round(play_y - (note.end - now) / defaults.LOOKAHEAD_SECONDS
                       * (play_y - 30))
            y0, y1 = max(30, min(y0, play_y)), max(30, min(y1, play_y))
            color = (245, 165, 66) if note.pitch < 60 else (188, 71, 171)
            cv2.rectangle(frame, (x0, min(y0, y1)),
                          (x1, max(y0 + 3, y1)), color, -1, cv2.LINE_AA)
        cv2.putText(frame, f"PianoVAM aligned score  t={now:07.2f}s", (18, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (239, 231, 225), 1, cv2.LINE_AA)
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg score encoder failed")
    return len(notes)


def validate_task_sample(sample_dir: Path) -> None:
    validate_sample(sample_dir)
    input_media = video_metadata(Path(sample_dir) / "input_video.mp4")
    target_media = video_metadata(Path(sample_dir) / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task_89 performance and score windows must have matching media properties")


class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.window_seconds = float(values.get("window_seconds", defaults.WINDOW_SECONDS))
        self.num_samples = values.get("num_samples")
        selection_file = values.get("selection_file")
        self.selected_windows = self._load_selection(Path(selection_file)) if selection_file else None
        source_inventory = values.get("source_inventory")
        source_inventory_sha256 = values.get("source_inventory_sha256")
        self.source_versions = (
            self._load_source_inventory(Path(source_inventory), str(source_inventory_sha256))
            if source_inventory else None
        )
        self.local_only = bool(values.get("local_only", False))
        self.validation_s3_uri = values.get("validation_s3_uri")
        self.validation_run_id = values.get("validation_run_id")
        self.final_s3_uri = values.get("final_s3_uri")
        self.s3_transfer_config = TransferConfig(
            max_concurrency=defaults.S3_TRANSFER_CONCURRENCY,
            num_download_attempts=defaults.S3_TRANSFER_DOWNLOAD_ATTEMPTS,
            use_threads=True,
        )
        if sum(bool(value) for value in (self.local_only, self.validation_s3_uri, self.final_s3_uri)) != 1:
            raise RuntimeError(
                "use exactly one of local_only, an exact Gate B validation URI, or the canonical Final URI"
            )
        if self.window_seconds < defaults.MIN_SECONDS:
            raise ValueError(f"window_seconds must be >= {defaults.MIN_SECONDS}")
        if self.validation_s3_uri:
            if not isinstance(self.validation_run_id, str):
                raise ValueError("validation_run_id is required with validation_s3_uri")
            self._validate_validation_uri(self.validation_s3_uri, self.validation_run_id)
        if self.final_s3_uri and str(self.final_s3_uri).rstrip("/") != defaults.FINAL_S3_URI:
            raise ValueError(f"Final URI must be exactly {defaults.FINAL_S3_URI}/")
        if (self.validation_s3_uri or self.final_s3_uri) and self.source_versions is None:
            raise ValueError("formal Validation/Final generation requires a version-pinned source inventory")
        self.generation_commit = (
            resolve_clean_commit(Path(__file__).resolve().parents[2])
            if (self.validation_s3_uri or self.final_s3_uri)
            else self._git_head()
        )
        self.s3 = boto3.client(
            "s3",
            region_name="us-east-2",
            endpoint_url=defaults.S3_ENDPOINT_URL,
            config=BotoConfig(
                max_pool_connections=defaults.S3_MAX_POOL_CONNECTIONS,
                retries={
                    "mode": "standard",
                    "max_attempts": defaults.S3_CLIENT_MAX_ATTEMPTS,
                },
                s3={"addressing_style": "virtual"},
            ),
        )

    @staticmethod
    def _git_head() -> str:
        repository = Path(__file__).resolve().parents[4]
        result = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True)
        head = result.stdout.strip()
        if len(head) != 40 or any(character not in "0123456789abcdef" for character in head):
            raise ValueError("cannot determine a full lowercase Git head SHA")
        return head

    @staticmethod
    def _validate_validation_uri(value: str, generation_run_id: str) -> None:
        expected = defaults.validation_s3_uri(generation_run_id)
        if value.rstrip("/") != expected:
            raise ValueError(f"validation S3 URI must be exactly {expected}")

    @staticmethod
    def _load_selection(path: Path) -> dict[str, list[dict]]:
        """Load a fixed Gate B selection without changing full-run candidate order."""
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid Gate B selection file: {path}") from error
        if document.get("schema_version") != "task89-gate-b-selection/1.0":
            raise ValueError("unsupported Gate B selection schema")
        candidates = document.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Gate B selection must contain at least one candidate")
        selected: dict[str, list[dict]] = {}
        indices: set[int] = set()
        for item in candidates:
            required = {"candidate_index", "stem", "split", "start_seconds", "duration_seconds"}
            if not isinstance(item, dict) or required - item.keys():
                raise ValueError("Gate B selection candidate is missing required fields")
            index = item["candidate_index"]
            if not isinstance(index, int) or index < 0 or index in indices:
                raise ValueError("Gate B selection candidate_index values must be unique zero-based integers")
            if not isinstance(item["stem"], str) or not isinstance(item["split"], str):
                raise ValueError("Gate B selection stem and split must be strings")
            if float(item["start_seconds"]) < 0 or float(item["duration_seconds"]) < defaults.MIN_SECONDS:
                raise ValueError("Gate B selection window is outside the task duration policy")
            indices.add(index)
            selected.setdefault(item["stem"], []).append(item)
        return selected

    @staticmethod
    def _load_source_inventory(path: Path, expected_sha256: str) -> dict[str, str]:
        if len(expected_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in expected_sha256
        ):
            raise ValueError("source inventory SHA-256 must be a lowercase digest")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("source inventory does not match --source-inventory-sha256")
        try:
            inventory = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("source inventory is not valid JSON") from error
        if (
            inventory.get("schema_version") != "task89-source-inventory/1"
            or inventory.get("bucket") != "__OMNI_TV2V_BUCKET__"
            or inventory.get("prefix")
            != "raw/taxonomy/Task_89_piano_performance_to_score_data-pipeline/"
            or inventory.get("object_count") != 540
            or inventory.get("total_bytes") != 45_264_358_491
            or inventory.get("versioned") is not True
        ):
            raise ValueError("source inventory identity differs from the admitted PianoVAM snapshot")
        objects = inventory.get("objects")
        if not isinstance(objects, list) or len(objects) != 540:
            raise ValueError("source inventory must contain exactly 540 versioned objects")
        versions: dict[str, str] = {}
        observed_bytes = 0
        for item in objects:
            if not isinstance(item, dict):
                raise ValueError("source inventory object entries must be JSON objects")
            key, version_id, size = item.get("key"), item.get("version_id"), item.get("size")
            if (
                not isinstance(key, str)
                or not key.startswith(inventory["prefix"])
                or not isinstance(version_id, str)
                or not version_id
                or not isinstance(size, int)
                or size < 0
                or key in versions
            ):
                raise ValueError("source inventory contains an invalid or duplicate object")
            versions[key] = version_id
            observed_bytes += size
        if observed_bytes != inventory["total_bytes"]:
            raise ValueError("source inventory object sizes do not match total_bytes")
        if versions.get(defaults.METADATA_KEY) != defaults.S3_METADATA_VERSION_ID:
            raise ValueError("source inventory metadata VersionId differs from the pinned manifest")
        return versions

    def _keys(self, prefix: str, suffix: str) -> dict[str, str]:
        if self.source_versions is not None:
            return {
                PurePosixPath(key).stem: key
                for key in self.source_versions
                if key.startswith(prefix) and key.lower().endswith(suffix)
            }
        result = {}
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket="__OMNI_TV2V_BUCKET__", Prefix=prefix):
            for item in page.get("Contents", []):
                key = item["Key"]
                if key.lower().endswith(suffix):
                    result[PurePosixPath(key).stem] = key
        return result

    def _get_object(self, key: str) -> bytes:
        arguments = {"Bucket": "__OMNI_TV2V_BUCKET__", "Key": key}
        if self.source_versions is not None:
            arguments["VersionId"] = self.source_versions[key]
        return self.s3.get_object(**arguments)["Body"].read()

    def _download_file(self, key: str, destination: Path) -> None:
        extra_args = (
            {"VersionId": self.source_versions[key]}
            if self.source_versions is not None else None
        )
        if extra_args:
            self.s3.download_file(
                "__OMNI_TV2V_BUCKET__",
                key,
                str(destination),
                ExtraArgs=extra_args,
                Config=self.s3_transfer_config,
            )
        else:
            self.s3.download_file(
                "__OMNI_TV2V_BUCKET__",
                key,
                str(destination),
                Config=self.s3_transfer_config,
            )

    def _video_url(self, key: str) -> str:
        params = {"Bucket": "__OMNI_TV2V_BUCKET__", "Key": key}
        if self.source_versions is not None:
            params["VersionId"] = self.source_versions[key]
        return self.s3.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=21_600
        )

    def pairs(self) -> list[tuple[str, str, str, str, float]]:
        videos = self._keys(defaults.VIDEO_PREFIX, ".mp4")
        midis = self._keys(defaults.MIDI_PREFIX, ".mid")
        raw_metadata = self._get_object(defaults.METADATA_KEY)
        if hashlib.sha256(raw_metadata).hexdigest() != defaults.METADATA_SHA256:
            raise ValueError("PianoVAM metadata.json does not match the pinned source snapshot")
        records = json.loads(raw_metadata.decode("utf-8"))
        admitted = {
            record["record_time"]: (record["split"], metadata_duration_seconds(record["duration"]))
            for record in records.values()
            if record.get("split") in defaults.ADMITTED_SPLITS
        }
        return [(stem, videos[stem], midis[stem], admitted[stem][0], admitted[stem][1])
                for stem in sorted(set(videos) & set(midis) & set(admitted))]

    def _actual_duration(
        self, pair: tuple[str, str, str, str, float]
    ) -> tuple[str, float]:
        stem, video_key, midi_key, _split, _declared_duration = pair
        with tempfile.TemporaryDirectory(prefix="task89-preflight-") as source_temp:
            video_path = Path(source_temp) / "performance.mp4"
            midi_path = Path(source_temp) / "score.mid"
            self._download_file(midi_key, midi_path)
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            try:
                decoded_video_duration = video_duration(self._video_url(video_key))
            except RuntimeError:
                self._download_file(video_key, video_path)
                decoded_video_duration = video_duration(video_path)
            duration = min(
                decoded_video_duration,
                float(midi.get_end_time()),
            )
        if duration < defaults.MIN_SECONDS:
            raise ValueError(
                f"{stem}: shared video/MIDI duration is below {defaults.MIN_SECONDS}s"
            )
        return stem, duration

    def run(self) -> list[str]:
        outputs: list[str] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        # This is the sole full-corpus counter.  It must never be reused as a
        # selected-window loop variable: selections are sparse, while canonical
        # IDs stay continuous across every admitted source record.
        next_candidate_index = -1
        generated_selection: set[int] = set()
        publish_uri = str(self.validation_s3_uri or self.final_s3_uri) if (
            self.validation_s3_uri or self.final_s3_uri
        ) else None
        pairs = self.pairs()
        with ThreadPoolExecutor(max_workers=defaults.PREFLIGHT_WORKERS) as executor:
            actual_durations = dict(executor.map(self._actual_duration, pairs))
        for stem, video_key, midi_key, split, declared_duration in pairs:
            with tempfile.TemporaryDirectory(prefix="task89-source-") as source_temp:
                source_root = Path(source_temp)
                video_path = source_root / "performance.mp4"
                midi_path = source_root / "score.mid"
                self._download_file(midi_key, midi_path)
                midi = pretty_midi.PrettyMIDI(str(midi_path))
                actual_duration = actual_durations[stem]
                video_downloaded = False
                all_windows = []
                start = 0.0
                while start < actual_duration:
                    duration = min(self.window_seconds, actual_duration - start)
                    if duration < defaults.MIN_SECONDS:
                        break
                    frame_count = int(round(duration * defaults.FPS))
                    next_candidate_index += 1
                    all_windows.append((next_candidate_index, start, frame_count / defaults.FPS))
                    start += self.window_seconds
                if self.selected_windows is None:
                    windows = all_windows
                else:
                    windows = []
                    for output_index, start, duration in all_windows:
                        for selected in self.selected_windows.get(stem, []):
                            selected_duration = int(round(float(selected["duration_seconds"]) * defaults.FPS)) / defaults.FPS
                            if abs(float(selected["start_seconds"]) - start) > 1e-6 or abs(selected_duration - duration) > 1e-6:
                                continue
                            if selected["split"] != split or int(selected["candidate_index"]) != output_index:
                                raise ValueError(f"{stem}: Gate B selection does not match full candidate ordering")
                            windows.append((output_index, start, duration))
                for output_index, start, duration in windows:
                    frame_count = int(round(duration * defaults.FPS))
                    if self.num_samples is not None and output_index >= int(self.num_samples):
                        return outputs
                    sample_id = f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{output_index:09d}"
                    destination = self.output_root / sample_id
                    if publish_uri and sample_exists(sample_id, publish_uri, s3_client=self.s3):
                        outputs.append(sample_id)
                    elif destination.exists():
                        validate_task_sample(destination)
                        if publish_uri:
                            publish_sample(destination, publish_uri, s3_client=self.s3)
                        outputs.append(str(destination))
                    else:
                        with tempfile.TemporaryDirectory(prefix="task89-window-") as temporary:
                            temporary_path = Path(temporary)
                            input_path = temporary_path / "input.mp4"
                            target_path = temporary_path / "target.mp4"
                            if not video_downloaded:
                                self._download_file(video_key, video_path)
                                if video_path.stat().st_size <= 0:
                                    raise RuntimeError(f"{stem}: downloaded performance video is empty")
                                video_downloaded = True
                            render_performance(video_path, input_path, start, duration, frame_count)
                            note_count = render_score(midi, target_path, start, frame_count)
                            input_media = video_metadata(input_path)
                            target_media = video_metadata(target_path)
                            source_id = f"{stem}:{start:.3f}-{start + duration:.3f}"
                            video_uri = f"s3://__OMNI_TV2V_BUCKET__/{video_key}"
                            metadata = {
                                "schema_version": "1.2",
                                "sample_id": sample_id,
                                "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME,
                                         "modality": "v2v"},
                                "source": {"dataset": defaults.DATASET_NAME, "split": split,
                                           "sample_id": source_id, "uri": video_uri},
                                "media": {"input": {"file": "input_video.mp4", **input_media},
                                          "target": {"file": "target_video.mp4", **target_media}},
                                "pipeline": {"name": defaults.TASK_NAME,
                                             "version": defaults.PIPELINE_VERSION,
                                             "commit": self.generation_commit},
                                "optional": {
                                    "midi_uri": f"s3://__OMNI_TV2V_BUCKET__/{midi_key}",
                                    "window": {"start_seconds": round(start, 6),
                                               "end_seconds": round(start + duration, 6),
                                               "duration_seconds": round(duration, 6)},
                                    "declared_duration_seconds": round(declared_duration, 6),
                                    "shared_decoded_duration_seconds": round(actual_duration, 6),
                                    "midi_note_count": note_count,
                                    "input_origin": "paired_upstream_performance_video",
                                    "target_origin": "deterministic_midi_piano_roll_render",
                                    "input_only_capable": False,
                                    "source_snapshot": defaults.SOURCE_SNAPSHOT,
                                    "source_metadata_sha256": defaults.METADATA_SHA256,
                                    "source_metadata_s3_version_id": defaults.S3_METADATA_VERSION_ID,
                                    "synchronization_contract": "PianoVAM v1.1 record_time is the shared MIDI/video zero; its corrected Sep 04-05 metadata supplies split/declared duration; windows use min(decoded video duration, MIDI end time)",
                                    "license": "CC BY-NC-SA 4.0",
                                },
                            }
                            metadata["identity"] = {
                                "sample_fingerprint": compute_sample_fingerprint(metadata)
                            }
                            write_sample(TaskSample(sample_id, defaults.PROMPT, input_path,
                                                    target_path, metadata), self.output_root)
                        validate_task_sample(destination)
                        if publish_uri:
                            publish_sample(destination, publish_uri, s3_client=self.s3)
                        outputs.append(str(destination))
                    # Gate B selections are specified in the immutable full-corpus
                    # candidate order.  Record that identity, not the per-recording
                    # loop counter, so the final completeness check proves every
                    # requested selection was actually admitted.
                    generated_selection.add(output_index)
        if self.selected_windows is not None:
            expected_selection = {
                int(item["candidate_index"])
                for windows in self.selected_windows.values() for item in windows
            }
            if generated_selection != expected_selection:
                raise ValueError("one or more Gate B selection candidates were not admitted")
        return outputs
