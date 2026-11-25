from __future__ import annotations

from pathlib import Path

import boto3
import pyarrow.parquet as pq

from .config import (
    CAMERA_KEY,
    EPISODES_PER_ROBOTWIN_TASK,
    RAW_BUCKET,
    RAW_ROOT,
    ROBOTWIN_TASKS,
)
from .models import EpisodeRecord


class RawRepository:
    def __init__(self, cache_root: Path, region: str) -> None:
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.s3 = boto3.client("s3", region_name=region)
        self._episodes: tuple[EpisodeRecord, ...] | None = None
        self._tasks: dict[int, str] | None = None
        self._file_offsets: dict[int, int] = {}
        self._loaded_file_index: int | None = None
        self._loaded_table = None

    def _download(self, key: str, relative_path: Path) -> Path:
        destination = self.cache_root / relative_path
        head = self.s3.head_object(Bucket=RAW_BUCKET, Key=key)
        expected_size = int(head["ContentLength"])
        if destination.exists():
            if destination.stat().st_size != expected_size:
                raise ValueError(
                    f"Cached Raw size mismatch; refusing overwrite: {destination}"
                )
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        if temporary.exists():
            raise ValueError(f"Partial cache requires manual inspection: {temporary}")
        self.s3.download_file(RAW_BUCKET, key, str(temporary))
        if temporary.stat().st_size != expected_size:
            raise ValueError(f"Downloaded Raw size mismatch: {key}")
        temporary.rename(destination)
        return destination

    def episodes(self) -> tuple[EpisodeRecord, ...]:
        if self._episodes is not None:
            return self._episodes
        key = f"{RAW_ROOT}/meta/episodes/chunk-000/file-000.parquet"
        path = self._download(key, Path("meta/episodes.parquet"))
        columns = [
            "episode_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
            f"videos/{CAMERA_KEY}/file_index",
            f"videos/{CAMERA_KEY}/from_timestamp",
            f"videos/{CAMERA_KEY}/to_timestamp",
            "tasks",
            "length",
        ]
        rows = pq.read_table(path, columns=columns).to_pylist()
        episodes = []
        for row in rows:
            episode_index = int(row["episode_index"])
            task_group_index = episode_index // EPISODES_PER_ROBOTWIN_TASK
            if task_group_index >= len(ROBOTWIN_TASKS):
                raise ValueError(f"Unknown RoboTwin task group: {episode_index}")
            record = EpisodeRecord(
                episode_index=episode_index,
                data_file_index=int(row["data/file_index"]),
                dataset_from_index=int(row["dataset_from_index"]),
                dataset_to_index=int(row["dataset_to_index"]),
                video_file_index=int(row[f"videos/{CAMERA_KEY}/file_index"]),
                video_from_timestamp=float(
                    row[f"videos/{CAMERA_KEY}/from_timestamp"]
                ),
                video_to_timestamp=float(
                    row[f"videos/{CAMERA_KEY}/to_timestamp"]
                ),
                instruction=str(row["tasks"][0]),
                length=int(row["length"]),
                robotwin_task=ROBOTWIN_TASKS[task_group_index],
            )
            if record.dataset_to_index - record.dataset_from_index != record.length:
                raise ValueError(f"Episode length mismatch: {record.episode_index}")
            episodes.append(record)
            self._file_offsets.setdefault(
                record.data_file_index,
                record.dataset_from_index,
            )
        episodes.sort(key=lambda item: item.episode_index)
        if [item.episode_index for item in episodes] != list(range(len(episodes))):
            raise ValueError("Episode indices are not continuous")
        expected_episode_count = (
            len(ROBOTWIN_TASKS) * EPISODES_PER_ROBOTWIN_TASK
        )
        if len(episodes) != expected_episode_count:
            raise ValueError(
                f"Expected {expected_episode_count} episodes, found {len(episodes)}"
            )
        self._episodes = tuple(episodes)
        return self._episodes

    def tasks(self) -> dict[int, str]:
        if self._tasks is not None:
            return self._tasks
        key = f"{RAW_ROOT}/meta/tasks.parquet"
        path = self._download(key, Path("meta/tasks.parquet"))
        rows = pq.read_table(path, columns=["task_index", "task"]).to_pylist()
        tasks = {int(row["task_index"]): str(row["task"]) for row in rows}
        if len(tasks) != len(rows):
            raise ValueError("Duplicate task_index in tasks.parquet")
        if sorted(tasks) != list(range(len(tasks))):
            raise ValueError("Task indices are not continuous")
        self._tasks = tasks
        return self._tasks

    def _data_table(self, file_index: int):
        if self._loaded_file_index == file_index:
            return self._loaded_table
        key = f"{RAW_ROOT}/data/chunk-000/file-{file_index:03d}.parquet"
        path = self._download(key, Path(f"data/file-{file_index:03d}.parquet"))
        self._loaded_table = pq.read_table(
            path,
            columns=[
                "action",
                "episode_index",
                "frame_index",
                "task_index",
                "timestamp",
            ],
        )
        self._loaded_file_index = file_index
        return self._loaded_table

    def actions_and_task(
        self,
        episode: EpisodeRecord,
    ) -> tuple[list[list[float]], int]:
        self.episodes()
        table = self._data_table(episode.data_file_index)
        local_start = (
            episode.dataset_from_index - self._file_offsets[episode.data_file_index]
        )
        window = table.slice(local_start, episode.length)
        episode_indices = window["episode_index"].to_pylist()
        frame_indices = window["frame_index"].to_pylist()
        if set(episode_indices) != {episode.episode_index}:
            raise ValueError(f"Data episode join mismatch: {episode.episode_index}")
        if frame_indices != list(range(episode.length)):
            raise ValueError(f"Data frame order mismatch: {episode.episode_index}")
        task_indices = set(window["task_index"].to_pylist())
        if len(task_indices) != 1:
            raise ValueError(f"Multiple task indices: {episode.episode_index}")
        task_index = int(next(iter(task_indices)))
        task_instruction = self.tasks().get(task_index)
        if task_instruction != episode.instruction:
            raise ValueError(
                f"Task instruction join mismatch: {episode.episode_index}"
            )
        actions = [
            [float(value) for value in action]
            for action in window["action"].to_pylist()
        ]
        return actions, task_index

    def source_key(self, episode: EpisodeRecord) -> str:
        return (
            f"{RAW_ROOT}/videos/{CAMERA_KEY}/chunk-000/"
            f"file-{episode.video_file_index:03d}.mp4"
        )

    def source_uri(self, episode: EpisodeRecord) -> str:
        return (
            f"s3://{RAW_BUCKET}/{self.source_key(episode)}"
            f"#episode_index={episode.episode_index}"
        )

    def source_url(self, episode: EpisodeRecord, expires_seconds: int = 7200) -> str:
        key = self.source_key(episode)
        self.s3.head_object(Bucket=RAW_BUCKET, Key=key)
        return self.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": RAW_BUCKET, "Key": key},
            ExpiresIn=expires_seconds,
        )
