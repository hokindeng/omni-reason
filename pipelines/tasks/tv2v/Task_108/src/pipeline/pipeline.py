"""Validated Raw-to-four-file pipeline for Task 108."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3

from core import (
    TaskSample,
    compute_sample_fingerprint,
    download_sample,
    publish_sample,
    sample_exists,
    validate_sample,
    video_encoding,
    video_metadata,
    write_sample,
)
from . import config as defaults
from .generate import (
    camera_compensated_future_transforms,
    candidate_config_paths,
    draw_input_frame,
    draw_target_frame,
    frame_path,
    human_video_mattes,
    load_config,
    load_pedestrian_boxes,
    load_track_annotations,
    resolve_frame_dir,
    resolve_gt_path,
    run_ffmpeg,
    transform_box,
    validate_future_person_mattes,
    validate_target_frame,
    validate_inputs,
)
from .population import build_population_configs
from .renderability import build_renderable_configs


def validate_task_sample(
    sample_dir: Path,
    *,
    expected_commit: str | None = None,
) -> None:
    """Enforce Task 108's noncausal marked-clip edit relationship."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir, expected_commit=expected_commit)
    input_media = video_metadata(sample_dir / "input_video.mp4")
    target_media = video_metadata(sample_dir / "target_video.mp4")
    for key in ("width", "height", "fps"):
        if input_media[key] != target_media[key]:
            raise ValueError(f"Task 108 input and target {key} must match")
    horizon = defaults.FUTURE_HORIZON_RAW_FRAMES
    if input_media["num_frames"] != target_media["num_frames"] + horizon:
        raise ValueError(
            "Task 108 input frame count must equal target frame count plus the future horizon"
        )
    if input_media != {
        "width": 640,
        "height": 360,
        "fps": 10.0,
        "num_frames": defaults.INPUT_FRAME_COUNT,
    }:
        raise ValueError("Task 108 input must be 640x360, 10 FPS, and 51 frames")
    if target_media != {
        "width": 640,
        "height": 360,
        "fps": 10.0,
        "num_frames": defaults.TARGET_FRAME_COUNT,
    }:
        raise ValueError("Task 108 target must be 640x360, 10 FPS, and 31 frames")
    for filename in ("input_video.mp4", "target_video.mp4"):
        if video_encoding(sample_dir / filename) != {
            "codec": "h264",
            "pixel_format": "yuv420p",
        }:
            raise ValueError("Task 108 videos must be H.264/yuv420p")


def validate_decoded_edit_region(
    expected_input,
    expected_target,
    observed_input_rgb,
    observed_target_rgb,
    frame_number: int,
) -> None:
    """Require the decoded target to contain the intended future-position edit."""
    import numpy as np

    expected_input_array = np.asarray(expected_input).astype(np.int16)
    expected_target_array = np.asarray(expected_target).astype(np.int16)
    expected_delta = np.max(
        np.abs(expected_target_array - expected_input_array),
        axis=2,
    )
    edit_mask = expected_delta >= 12
    if int(np.count_nonzero(edit_mask)) < 25:
        raise ValueError(f"Task 108 frame {frame_number} has no measurable expected edit region")
    observed_target_array = observed_target_rgb.astype(np.int16)
    observed_input_array = observed_input_rgb.astype(np.int16)
    target_error = float(
        np.mean(np.abs(observed_target_array - expected_target_array)[edit_mask])
    )
    missing_edit_error = float(
        np.mean(np.abs(observed_input_array - expected_target_array)[edit_mask])
    )
    maximum_target_error = max(18.0, missing_edit_error * 0.5)
    if (
        missing_edit_error < 6.0
        or target_error > maximum_target_error
        or target_error + 3.0 >= missing_edit_error
    ):
        raise ValueError(
            f"Task 108 decoded target frame {frame_number} does not preserve the "
            f"expected future-position edit (ROI MAE={target_error:.3f}, "
            f"maximum allowed ROI MAE={maximum_target_error:.3f}, "
            f"missing-edit MAE={missing_edit_error:.3f})"
        )


def validate_decoded_input_frame(
    expected_input,
    observed_input_rgb,
    frame_number: int,
) -> None:
    """Require one decoded input frame to match the marked source rendering."""
    import numpy as np

    input_error = float(
        np.mean(
            np.abs(
                observed_input_rgb.astype(np.int16)
                - np.asarray(expected_input).astype(np.int16)
            )
        )
    )
    if input_error > 8.0:
        raise ValueError(
            f"Task 108 decoded input frame {frame_number} disagrees with "
            f"Raw/config rendering (MAE={input_error:.3f})"
        )


def validate_decoded_target_frame(
    expected_input,
    expected_target,
    observed_input_rgb,
    observed_target_rgb,
    frame_number: int,
) -> None:
    """Require one decoded target frame to match and preserve the intended edit."""
    import numpy as np

    target_error = float(
        np.mean(
            np.abs(
                observed_target_rgb.astype(np.int16)
                - np.asarray(expected_target).astype(np.int16)
            )
        )
    )
    if target_error > 8.0:
        raise ValueError(
            f"Task 108 decoded target frame {frame_number} disagrees with "
            f"Raw/config rendering (MAE={target_error:.3f})"
        )
    validate_decoded_edit_region(
        expected_input,
        expected_target,
        observed_input_rgb,
        observed_target_rgb,
        frame_number,
    )


class TaskPipeline:
    def __init__(self, values: dict | None = None):
        values = values or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.config_path = Path(values.get("config", defaults.CONFIG_PATH))
        self.population_audit = (
            Path(values["population_audit"]) if values.get("population_audit") else None
        )
        self.renderability_audit = (
            Path(values["renderability_audit"])
            if values.get("renderability_audit")
            else None
        )
        self.num_samples = values.get("num_samples")
        self.sample_numbers = [
            int(number) for number in values.get("sample_numbers", [])
        ]
        self.publish_uri = values.get("publish_uri")
        self.generation_run_id = values.get("generation_run_id")
        self.allow_final = bool(values.get("allow_final_after_gate_b", False))
        self.approved_merge_sha = values.get("approved_merge_sha")
        self.local_only = bool(values.get("local_only", False))
        self.dry_run = bool(values.get("dry_run", False))
        self.resume = bool(values.get("resume", True))
        self._s3 = None
        self.producing_commit = self._git_head(require_clean=False)[0]
        if self.renderability_audit and not self.population_audit:
            raise ValueError("--renderability-audit requires --population-audit")
        if self.local_only and self.publish_uri:
            raise ValueError("--local-only and --publish-uri cannot be used together")
        if self.publish_uri:
            self._validate_publish_destination()

    @property
    def s3(self):
        if self._s3 is None:
            self._s3 = boto3.client("s3", region_name="us-east-2")
        return self._s3

    def _download(self, key: str, destination: Path) -> None:
        refresh_from_s3 = bool(self.publish_uri)
        if destination.exists() and destination.stat().st_size > 0 and not refresh_from_s3:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        parsed = urlparse(defaults.RAW_S3_URI)
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            dir=destination.parent,
            delete=False,
        ) as handle:
            staged = Path(handle.name)
        try:
            self.s3.download_file(
                parsed.netloc,
                f"{parsed.path.strip('/')}/{key}",
                str(staged),
            )
            if staged.stat().st_size <= 0:
                raise ValueError(f"Downloaded Raw object is empty: {key}")
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)

    def _validate_publish_destination(self) -> None:
        validation_pattern = (
            r"s3://__OMNI_TV2V_BUCKET__/validation/Task_108_pedestrian_future_position_edit/"
            r"runs/([0-9a-f]{64})/gate-b/?"
        )
        match = re.fullmatch(validation_pattern, str(self.publish_uri))
        if match:
            uri_run_id = match.group(1)
            if self.generation_run_id != uri_run_id:
                raise ValueError(
                    "Validation publishing requires --generation-run-id matching the URI"
                )
            self.producing_commit, _ = self._git_head(require_clean=True)
            return
        if (
            str(self.publish_uri).rstrip("/") == defaults.FINAL_S3_URI
            and self.allow_final
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", str(self.generation_run_id)):
                raise ValueError(
                    "Final publishing requires a 64-hex --generation-run-id for "
                    "the Full run manifest"
                )
            head, repository_root = self._git_head(require_clean=True)
            self.producing_commit = head
            if self.approved_merge_sha != head:
                raise ValueError(
                    "Final publishing requires --approved-merge-sha matching clean HEAD"
                )
            if not self._git_is_ancestor(head, "origin/dev", repository_root):
                raise ValueError(
                    "Final publishing requires approved clean HEAD to be contained in origin/dev"
                )
            return
        raise ValueError(
            "Publish URI must be a Workflow 3.5 content-addressed Gate B run, "
            "or the exact canonical Final prefix "
            "with --allow-final-after-gate-b"
        )

    @staticmethod
    def _git_output(command: list[str], cwd: Path) -> str:
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise ValueError(f"Git inspection failed: {' '.join(command)}") from exc
        if result.returncode != 0:
            raise ValueError(f"Git inspection failed: {' '.join(command)}")
        return result.stdout.strip()

    def _git_head(self, *, require_clean: bool) -> tuple[str, Path]:
        start = Path(__file__).resolve().parent
        repository_root = Path(
            self._git_output(["git", "rev-parse", "--show-toplevel"], start)
        )
        if require_clean:
            status = self._git_output(
                ["git", "status", "--porcelain", "--untracked-files=all"],
                repository_root,
            )
            if status:
                raise ValueError(
                    "Publishing requires a clean tracked and untracked Git worktree"
                )
        head = self._git_output(["git", "rev-parse", "HEAD"], repository_root)
        return head, repository_root

    @staticmethod
    def _git_is_ancestor(ancestor: str, descendant: str, cwd: Path) -> bool:
        try:
            result = subprocess.run(
                ["git", "merge-base", "--is-ancestor", ancestor, descendant],
                cwd=cwd,
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise ValueError("Git ancestry inspection failed") from exc
        if result.returncode not in (0, 1):
            raise ValueError("Git ancestry inspection failed")
        return result.returncode == 0

    def ensure_raw(self, config: dict) -> None:
        frame_root = self.raw_root / "images" / config["split"] / config["sequence"] / "img1"
        start = int(config["raw_frame_start"])
        last = start + int(config["raw_frame_count"]) - 1
        for frame_no in range(start, last + 1):
            self._download(
                f"images/{config['split']}/{config['sequence']}/img1/{frame_no:06d}.jpg",
                frame_root / f"{frame_no:06d}.jpg",
            )
        self._download(
            f"data/gt/{config['split']}-00000-of-00001.parquet",
            self.raw_root
            / "data"
            / "gt"
            / f"{config['split']}-00000-of-00001.parquet",
        )

    def _sample_id(self, config: dict) -> str:
        return (
            f"{defaults.TASK_ID}_{defaults.TASK_NAME}_"
            f"{int(config['sample_number']):09d}"
        )

    def _task_metadata(self) -> dict:
        return {
            "id": defaults.TASK_ID,
            "name": defaults.TASK_NAME,
            "modality": "v2v",
        }

    def _source_metadata(self, config: dict) -> dict:
        return {
            "dataset": defaults.DATASET_NAME,
            "split": config["split"],
            "sample_id": config["candidate_id"],
            "uri": (
                f"{defaults.RAW_S3_URI}/images/{config['split']}/"
                f"{config['sequence']}/"
            ),
        }

    def _optional_metadata(self, config: dict) -> dict:
        start = int(config["raw_frame_start"])
        input_count = int(config["raw_frame_count"])
        target_count = int(config["rendered_frame_count"])
        horizon = int(config["future_horizon_raw_frames"])
        optional = {
            "sequence": config["sequence"],
            "track_id": int(config["track_id"]),
            "input_window": {
                "start_frame": start,
                "end_frame": start + input_count - 1,
            },
            "target_current_window": {
                "start_frame": start,
                "end_frame": start + target_count - 1,
            },
            "target_future_reference_window": {
                "start_frame": start + horizon,
                "end_frame": start + target_count - 1 + horizon,
            },
            "selection_stratum": config["selection_stratum"],
        }
        if "annotation_audit_sample_number" in config:
            optional["annotation_audit_sample_number"] = int(
                config["annotation_audit_sample_number"]
            )
        return optional

    def _validate_existing(self, sample_dir: Path, config: dict, sample_id: str) -> None:
        validate_task_sample(
            sample_dir,
            expected_commit=self.producing_commit,
        )
        metadata = json.loads((Path(sample_dir) / "metadata.json").read_text(encoding="utf-8"))
        expected = {
            "task": self._task_metadata(),
            "source": self._source_metadata(config),
            "optional": self._optional_metadata(config),
        }
        expected_fingerprint = compute_sample_fingerprint(expected)
        if metadata["task"] != expected["task"] or metadata["source"] != expected["source"]:
            raise ValueError(f"Existing {sample_id} does not match the selected candidate")
        if metadata["optional"] != expected["optional"]:
            raise ValueError(f"Existing {sample_id} has stale sample-specific facts")
        if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
            raise ValueError(f"Existing {sample_id} has a stale fingerprint")
        if metadata["pipeline"] != {
            "name": defaults.TASK_NAME,
            "version": defaults.PIPELINE_VERSION,
            "commit": self.producing_commit,
        }:
            raise ValueError(f"Existing {sample_id} was not produced by this pipeline version")
        prompt = (Path(sample_dir) / "prompt.txt").read_text(encoding="utf-8").strip()
        if prompt != config["prompt"].strip():
            raise ValueError(f"Existing {sample_id} has a stale prompt")
        self._validate_rendered_content(Path(sample_dir), config)

    def _validate_rendered_content(self, sample_dir: Path, config: dict) -> None:
        """Compare every decoded frame with the current marked Raw/config rendering."""
        import cv2
        from PIL import Image

        frame_dir = resolve_frame_dir(
            self.raw_root, config["split"], config["sequence"]
        )
        gt_path = resolve_gt_path(self.raw_root, config["split"])
        annotations = load_track_annotations(
            gt_path,
            config["sequence"],
            int(config["track_id"]),
        )
        start = int(config["raw_frame_start"])
        input_count = int(config["raw_frame_count"])
        target_count = int(config["rendered_frame_count"])
        horizon = int(config["future_horizon_raw_frames"])
        width, height = int(config["output_width"]), int(config["output_height"])
        first = Image.open(frame_path(frame_dir, start)).convert("RGB")
        sx, sy = width / first.width, height / first.height
        resized_sources = [
            Image.open(frame_path(frame_dir, frame_no))
            .convert("RGB")
            .resize((width, height), Image.Resampling.LANCZOS)
            for frame_no in range(start, start + input_count)
        ]
        selected_boxes = [
            annotations[frame_no].bbox.scaled(sx, sy)
            for frame_no in range(start, start + input_count)
        ]
        pedestrian_boxes = load_pedestrian_boxes(
            gt_path,
            config["sequence"],
            range(start, start + input_count),
        )
        moving_boxes = [
            [
                box.scaled(sx, sy)
                for box in pedestrian_boxes[frame_no]
            ]
            for frame_no in range(start, start + input_count)
        ]
        human_mattes = human_video_mattes(resized_sources, selected_boxes)
        validate_future_person_mattes(
            human_mattes[horizon : horizon + target_count],
            selected_boxes[horizon : horizon + target_count],
        )
        camera_transforms, _ = camera_compensated_future_transforms(
            resized_sources,
            selected_boxes,
            moving_boxes,
            horizon,
            target_count,
        )
        input_capture = cv2.VideoCapture(str(sample_dir / "input_video.mp4"))
        target_capture = cv2.VideoCapture(str(sample_dir / "target_video.mp4"))
        try:
            for offset, frame_no in enumerate(range(start, start + input_count)):
                input_ok, observed_input = input_capture.read()
                if not input_ok:
                    raise ValueError(f"Could not decode Task 108 input frame {offset + 1}")
                resized = resized_sources[offset]
                current = annotations[frame_no].bbox.scaled(sx, sy)
                expected_input = draw_input_frame(resized, current)
                observed_input_rgb = cv2.cvtColor(observed_input, cv2.COLOR_BGR2RGB)
                validate_decoded_input_frame(
                    expected_input,
                    observed_input_rgb,
                    offset + 1,
                )
                if offset >= target_count:
                    continue
                target_ok, observed_target = target_capture.read()
                if not target_ok:
                    raise ValueError(f"Could not decode Task 108 target frame {offset + 1}")
                future_no = frame_no + horizon
                future = annotations[future_no].bbox.scaled(sx, sy)
                expected_target = draw_target_frame(
                    expected_input,
                    resized_sources[offset + horizon],
                    human_mattes[offset + horizon],
                    current,
                    future,
                    1.0,
                    camera_transforms[offset],
                )
                observed_target_rgb = cv2.cvtColor(observed_target, cv2.COLOR_BGR2RGB)
                validate_decoded_target_frame(
                    expected_input,
                    expected_target,
                    observed_input_rgb,
                    observed_target_rgb,
                    offset + 1,
                )
        finally:
            input_capture.release()
            target_capture.release()

    @staticmethod
    def _validate_new_encoding(
        input_path: Path,
        target_path: Path,
        input_frames: Path,
        target_frames: Path,
        input_count: int,
        target_count: int,
    ) -> None:
        """Apply the resume/remote decoded-pixel gates before a new sample is written."""
        import cv2
        from PIL import Image

        input_capture = cv2.VideoCapture(str(input_path))
        target_capture = cv2.VideoCapture(str(target_path))
        try:
            for offset in range(input_count):
                frame_number = offset + 1
                input_ok, observed_input = input_capture.read()
                if not input_ok:
                    raise ValueError(
                        f"Could not decode Task 108 input frame {frame_number}"
                    )
                expected_input = Image.open(
                    input_frames / f"{frame_number:08d}.png"
                ).convert("RGB")
                observed_input_rgb = cv2.cvtColor(
                    observed_input,
                    cv2.COLOR_BGR2RGB,
                )
                validate_decoded_input_frame(
                    expected_input,
                    observed_input_rgb,
                    frame_number,
                )
                if offset >= target_count:
                    continue
                target_ok, observed_target = target_capture.read()
                if not target_ok:
                    raise ValueError(
                        f"Could not decode Task 108 target frame {frame_number}"
                    )
                expected_target = Image.open(
                    target_frames / f"{frame_number:08d}.png"
                ).convert("RGB")
                observed_target_rgb = cv2.cvtColor(
                    observed_target,
                    cv2.COLOR_BGR2RGB,
                )
                validate_decoded_target_frame(
                    expected_input,
                    expected_target,
                    observed_input_rgb,
                    observed_target_rgb,
                    frame_number,
                )
        finally:
            input_capture.release()
            target_capture.release()

    def _validate_remote(self, config: dict, sample_id: str) -> None:
        with tempfile.TemporaryDirectory(prefix="task108-remote-") as temporary_dir:
            sample_dir = download_sample(
                sample_id,
                self.publish_uri,
                Path(temporary_dir),
                s3_client=self.s3,
            )
            self._validate_existing(sample_dir, config, sample_id)

    def _render(self, config: dict, sample_id: str) -> Path:
        frame_dir = resolve_frame_dir(
            self.raw_root, config["split"], config["sequence"]
        )
        gt_path = resolve_gt_path(self.raw_root, config["split"])
        annotations = load_track_annotations(
            gt_path,
            config["sequence"],
            int(config["track_id"]),
        )
        start = int(config["raw_frame_start"])
        input_count = int(config["raw_frame_count"])
        target_count = int(config["rendered_frame_count"])
        horizon = int(config["future_horizon_raw_frames"])
        fps = int(config["presentation_fps"])
        width, height = int(config["output_width"]), int(config["output_height"])

        from PIL import Image

        first = Image.open(frame_path(frame_dir, start)).convert("RGB")
        sx, sy = width / first.width, height / first.height
        resized_sources = [
            Image.open(frame_path(frame_dir, frame_no))
            .convert("RGB")
            .resize((width, height), Image.Resampling.LANCZOS)
            for frame_no in range(start, start + input_count)
        ]
        selected_boxes = [
            annotations[frame_no].bbox.scaled(sx, sy)
            for frame_no in range(start, start + input_count)
        ]
        pedestrian_boxes = load_pedestrian_boxes(
            gt_path,
            config["sequence"],
            range(start, start + input_count),
        )
        moving_boxes = [
            [
                box.scaled(sx, sy)
                for box in pedestrian_boxes[frame_no]
            ]
            for frame_no in range(start, start + input_count)
        ]
        human_mattes = human_video_mattes(resized_sources, selected_boxes)
        validate_future_person_mattes(
            human_mattes[horizon : horizon + target_count],
            selected_boxes[horizon : horizon + target_count],
        )
        camera_transforms, _ = camera_compensated_future_transforms(
            resized_sources,
            selected_boxes,
            moving_boxes,
            horizon,
            target_count,
        )
        with tempfile.TemporaryDirectory(prefix="task108-") as temporary_dir:
            temporary = Path(temporary_dir)
            input_frames, target_frames = temporary / "input", temporary / "target"
            input_frames.mkdir()
            target_frames.mkdir()
            for offset, frame_no in enumerate(range(start, start + input_count)):
                resized = resized_sources[offset]
                current = annotations[frame_no].bbox.scaled(sx, sy)
                marked = draw_input_frame(resized, current)
                marked.save(input_frames / f"{offset + 1:08d}.png")
                if offset >= target_count:
                    continue
                future_no = frame_no + horizon
                future = annotations[future_no].bbox.scaled(sx, sy)
                target = draw_target_frame(
                    marked,
                    resized_sources[offset + horizon],
                    human_mattes[offset + horizon],
                    current,
                    future,
                    1.0,
                    camera_transforms[offset],
                )
                displayed_future = transform_box(
                    future,
                    camera_transforms[offset],
                )
                validate_target_frame(marked, target, current, displayed_future)
                target.save(target_frames / f"{offset + 1:08d}.png")

            input_path, target_path = temporary / "input.mp4", temporary / "target.mp4"
            run_ffmpeg(input_frames, input_path, fps)
            run_ffmpeg(target_frames, target_path, fps)
            self._validate_new_encoding(
                input_path,
                target_path,
                input_frames,
                target_frames,
                input_count,
                target_count,
            )
            input_media, target_media = video_metadata(input_path), video_metadata(target_path)
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": self._task_metadata(),
                "source": self._source_metadata(config),
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                    "commit": self.producing_commit,
                },
                "optional": self._optional_metadata(config),
            }
            metadata["identity"] = {
                "sample_fingerprint": compute_sample_fingerprint(metadata)
            }
            return write_sample(
                TaskSample(sample_id, config["prompt"], input_path, target_path, metadata),
                self.output_root,
            )

    def run(self) -> list[Path]:
        if self.num_samples is not None and int(self.num_samples) < 1:
            raise ValueError("num_samples must be at least 1")
        if self.num_samples is not None and self.sample_numbers:
            raise ValueError("--num-samples and --sample-number cannot be combined")
        if len(self.sample_numbers) != len(set(self.sample_numbers)):
            raise ValueError("--sample-number values must be unique")
        paths = candidate_config_paths(self.config_path)
        pinned_configs = [load_config(path) for path in paths]
        config_sources = [path.name for path in paths]
        configs = pinned_configs
        if self.population_audit:
            population_report = json.loads(
                self.population_audit.read_text(encoding="utf-8")
            )
            self.ensure_raw(pinned_configs[0])
            gt_path = resolve_gt_path(self.raw_root, "train")
            if (
                population_report["groundtruth"]["sha256"]
                != self._sha256_file(gt_path)
            ):
                raise ValueError(
                    "Population audit ground-truth SHA-256 does not match local Raw"
                )
            configs = build_population_configs(population_report, pinned_configs)
            config_sources = [self.population_audit.name] * len(configs)
            if self.renderability_audit:
                renderability_report = json.loads(
                    self.renderability_audit.read_text(encoding="utf-8")
                )
                configs = build_renderable_configs(
                    renderability_report,
                    population_audit=self.population_audit,
                    population_report=population_report,
                    configs=configs,
                )
                config_sources = [self.renderability_audit.name] * len(configs)
            elif not self.dry_run:
                raise ValueError(
                    "Generation from --population-audit requires the complete "
                    "--renderability-audit"
                )
        if self.sample_numbers:
            if min(self.sample_numbers) < 1 or max(self.sample_numbers) > len(configs):
                raise ValueError(
                    f"--sample-number must be between 1 and {len(configs)}"
                )
            selected = [
                (configs[number - 1], config_sources[number - 1])
                for number in sorted(self.sample_numbers)
            ]
        else:
            limit = int(self.num_samples) if self.num_samples is not None else len(configs)
            selected = list(zip(configs[:limit], config_sources[:limit]))
        validations: list[dict] = []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)

        for config, config_source in selected:
            self.ensure_raw(config)
            validation = validate_inputs(config, self.raw_root)
            validation["config"] = config_source
            validations.append(validation)
            if self.dry_run:
                continue

            sample_id = self._sample_id(config)
            destination = self.output_root / sample_id
            if self.resume and destination.exists():
                self._validate_existing(destination, config, sample_id)
                if self.publish_uri:
                    publish_sample(destination, self.publish_uri, s3_client=self.s3)
                    self._validate_remote(config, sample_id)
                print(f"[skip] {sample_id} already exists locally and is valid")
                continue
            if self.resume and self.publish_uri and sample_exists(
                sample_id, self.publish_uri, s3_client=self.s3
            ):
                self._validate_remote(config, sample_id)
                print(f"[skip] {sample_id} already exists at the publish destination")
                continue

            try:
                output = self._render(config, sample_id)
            except Exception as exc:
                raise RuntimeError(
                    f"Rendering failed for {sample_id} "
                    f"({config['candidate_id']}): {exc}"
                ) from exc
            validate_task_sample(
                output,
                expected_commit=self.producing_commit,
            )
            if self.publish_uri:
                publish_sample(output, self.publish_uri, s3_client=self.s3)
                self._validate_remote(config, sample_id)
            outputs.append(output)

        if self.dry_run:
            print(json.dumps(validations, indent=2))
        return outputs

    @staticmethod
    def _sha256_file(path: Path) -> str:
        import hashlib

        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
