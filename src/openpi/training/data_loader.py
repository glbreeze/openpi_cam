from collections.abc import Iterator, Sequence
import dataclasses
import json
import logging
import multiprocessing
import os
import pathlib
import random
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import datasets as hf_datasets
import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import pandas as pd
import torch

import openpi.models.model as _model
from openpi.shared import openarm_cache
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
from openpi.training.idle_filter import IdleFilteredDataset
from openpi.training.idle_filter import compute_active_indices
from openpi.training.idle_filter import load_precomputed_indices
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


def _query_hf_dataset_fixed(self, query_indices: dict[str, list[int]]) -> dict:
    # On a filtered dataset, honor repeated episode-end padding indices. Reading the backing
    # table of a non-contiguous HF selection would ignore its index mapping.
    view = getattr(self, "idle_filter_action_view", None)
    if view is not None:
        return {
            key: torch.tensor(view[q_idx][key].to_pylist())
            for key, q_idx in query_indices.items()
            if key not in self.meta.video_keys
        }
    return {
        key: torch.tensor(self.hf_dataset.select(q_idx).data[key].to_pylist())
        for key, q_idx in query_indices.items()
        if key not in self.meta.video_keys
    }


lerobot_dataset.LeRobotDataset._query_hf_dataset = _query_hf_dataset_fixed  # noqa: SLF001
_PREDECODED_VIDEO_ARRAY_CACHE: dict[str, np.ndarray] = {}
_MISSING_PREDECODED_VIDEO_CACHE_FILES: set[str] = set()


def get_lerobot_dataset_root(repo_id: str) -> pathlib.Path:
    return pathlib.Path(lerobot_dataset.HF_LEROBOT_HOME) / repo_id


def _read_lerobot_info(repo_id: str) -> dict | None:
    info_path = get_lerobot_dataset_root(repo_id) / "meta" / "info.json"
    if not info_path.exists():
        return None
    return json.loads(info_path.read_text())


def is_robotwin_lerobot_v3(repo_id: str) -> bool:
    info = _read_lerobot_info(repo_id)
    if info is None:
        return False
    return info.get("codebase_version") == "v3.0" and repo_id == "lerobot/robotwin_unified"


class RobotwinLeRobotV3Dataset(torch.utils.data.Dataset):
    """Minimal LeRobot v3 reader for robotwin_unified.

    This bypasses the old v2.1-only `LeRobotDatasetMetadata` path and reads the
    v3 parquet/video structure directly from disk.
    """

    def __init__(self, repo_id: str, *, action_horizon: int, task_indices: Sequence[int] = ()):
        self._repo_id = repo_id
        self._root = get_lerobot_dataset_root(repo_id)
        self._info = _read_lerobot_info(repo_id)
        if self._info is None:
            raise FileNotFoundError(f"Missing LeRobot metadata for {repo_id} at {self._root / 'meta' / 'info.json'}")
        if self._info.get("codebase_version") != "v3.0":
            raise ValueError(f"{repo_id} is not a LeRobot v3 dataset")

        self._fps = int(self._info["fps"])
        self._action_horizon = action_horizon
        self._task_map = self._load_task_map()
        self._episode_ranges, self._episode_video_metadata = self._load_episode_metadata()
        self._hf_dataset = self._load_data_table()
        self._row_indices = self._select_row_indices(task_indices)

    def _load_task_map(self) -> dict[int, str]:
        import pyarrow.dataset as pa_dataset

        tasks_path = self._root / "meta" / "tasks.parquet"
        table = pa_dataset.dataset(tasks_path, format="parquet").to_table(columns=["task_index", "task"])
        task_indices = table.column("task_index").to_pylist()
        tasks = table.column("task").to_pylist()
        return {int(task_index): str(task) for task_index, task in zip(task_indices, tasks, strict=True)}

    def _load_episode_metadata(
        self,
    ) -> tuple[
        dict[int, tuple[int, int]],
        dict[int, dict[str, tuple[int, int, float, float]]],
    ]:
        import pyarrow.dataset as pa_dataset

        episodes_root = self._root / "meta" / "episodes"
        table = pa_dataset.dataset(episodes_root, format="parquet").to_table(
            columns=[
                "episode_index",
                "dataset_from_index",
                "dataset_to_index",
                "videos/observation.images.cam_high/chunk_index",
                "videos/observation.images.cam_high/file_index",
                "videos/observation.images.cam_high/from_timestamp",
                "videos/observation.images.cam_high/to_timestamp",
                "videos/observation.images.cam_left_wrist/chunk_index",
                "videos/observation.images.cam_left_wrist/file_index",
                "videos/observation.images.cam_left_wrist/from_timestamp",
                "videos/observation.images.cam_left_wrist/to_timestamp",
                "videos/observation.images.cam_right_wrist/chunk_index",
                "videos/observation.images.cam_right_wrist/file_index",
                "videos/observation.images.cam_right_wrist/from_timestamp",
                "videos/observation.images.cam_right_wrist/to_timestamp",
            ]
        )
        episode_indices = table.column("episode_index").to_pylist()
        from_indices = table.column("dataset_from_index").to_pylist()
        to_indices = table.column("dataset_to_index").to_pylist()
        cam_high_chunk_indices = table.column("videos/observation.images.cam_high/chunk_index").to_pylist()
        cam_high_file_indices = table.column("videos/observation.images.cam_high/file_index").to_pylist()
        cam_high_from_timestamps = table.column("videos/observation.images.cam_high/from_timestamp").to_pylist()
        cam_high_to_timestamps = table.column("videos/observation.images.cam_high/to_timestamp").to_pylist()
        cam_left_chunk_indices = table.column("videos/observation.images.cam_left_wrist/chunk_index").to_pylist()
        cam_left_file_indices = table.column("videos/observation.images.cam_left_wrist/file_index").to_pylist()
        cam_left_from_timestamps = table.column("videos/observation.images.cam_left_wrist/from_timestamp").to_pylist()
        cam_left_to_timestamps = table.column("videos/observation.images.cam_left_wrist/to_timestamp").to_pylist()
        cam_right_chunk_indices = table.column("videos/observation.images.cam_right_wrist/chunk_index").to_pylist()
        cam_right_file_indices = table.column("videos/observation.images.cam_right_wrist/file_index").to_pylist()
        cam_right_from_timestamps = table.column("videos/observation.images.cam_right_wrist/from_timestamp").to_pylist()
        cam_right_to_timestamps = table.column("videos/observation.images.cam_right_wrist/to_timestamp").to_pylist()

        episode_ranges: dict[int, tuple[int, int]] = {}
        episode_video_metadata: dict[int, dict[str, tuple[int, int, float, float]]] = {}
        for (
            episode_index,
            from_index,
            to_index,
            cam_high_chunk_index,
            cam_high_file_index,
            cam_high_from_timestamp,
            cam_high_to_timestamp,
            cam_left_chunk_index,
            cam_left_file_index,
            cam_left_from_timestamp,
            cam_left_to_timestamp,
            cam_right_chunk_index,
            cam_right_file_index,
            cam_right_from_timestamp,
            cam_right_to_timestamp,
        ) in zip(
            episode_indices,
            from_indices,
            to_indices,
            cam_high_chunk_indices,
            cam_high_file_indices,
            cam_high_from_timestamps,
            cam_high_to_timestamps,
            cam_left_chunk_indices,
            cam_left_file_indices,
            cam_left_from_timestamps,
            cam_left_to_timestamps,
            cam_right_chunk_indices,
            cam_right_file_indices,
            cam_right_from_timestamps,
            cam_right_to_timestamps,
            strict=True,
        ):
            ep_idx = int(episode_index)
            start = int(from_index)
            end = int(to_index)
            episode_ranges[ep_idx] = (start, end)
            episode_video_metadata[ep_idx] = {
                "observation.images.cam_high": (
                    int(cam_high_chunk_index),
                    int(cam_high_file_index),
                    float(cam_high_from_timestamp),
                    float(cam_high_to_timestamp),
                ),
                "observation.images.cam_left_wrist": (
                    int(cam_left_chunk_index),
                    int(cam_left_file_index),
                    float(cam_left_from_timestamp),
                    float(cam_left_to_timestamp),
                ),
                "observation.images.cam_right_wrist": (
                    int(cam_right_chunk_index),
                    int(cam_right_file_index),
                    float(cam_right_from_timestamp),
                    float(cam_right_to_timestamp),
                ),
            }

        return episode_ranges, episode_video_metadata

    def _load_data_table(self):
        import datasets

        data_glob = str(self._root / "data" / "chunk-*" / "file-*.parquet")
        return datasets.load_dataset("parquet", data_files=data_glob, split="train")

    def _select_row_indices(self, task_indices: Sequence[int]) -> list[int] | None:
        if not task_indices:
            return None

        missing_task_indices = sorted(set(task_indices) - set(self._task_map))
        if missing_task_indices:
            raise ValueError(f"task_indices not found in dataset metadata: {missing_task_indices}")

        allowed_task_indices = set(task_indices)
        row_indices = [
            row_index
            for row_index, task_index in enumerate(self._hf_dataset["task_index"])
            if int(task_index) in allowed_task_indices
        ]
        if not row_indices:
            raise ValueError(f"No rows matched task_indices={tuple(task_indices)} for {self._repo_id}")

        logging.info(
            "Filtering %s to task_indices=%s (%s frames)",
            self._repo_id,
            tuple(task_indices),
            len(row_indices),
        )
        return row_indices

    def _action_chunk(self, global_index: int, episode_index: int) -> np.ndarray:
        ep_start, ep_end = self._episode_ranges[episode_index]
        query_indices = [max(ep_start, min(ep_end - 1, global_index + delta)) for delta in range(self._action_horizon)]
        action_rows = self._hf_dataset.select(query_indices)["action"]
        return np.asarray(action_rows, dtype=np.float32)

    def _read_video_frame(self, video_key: str, chunk_index: int, file_index: int, local_index: int) -> np.ndarray:
        import imageio.v3 as iio

        rel_path = self._info["video_path"].format(
            video_key=video_key,
            chunk_index=chunk_index,
            file_index=file_index,
        )
        return iio.imread(self._root / rel_path, index=local_index)

    def _video_frame_for_episode(self, video_key: str, episode_index: int, timestamp: float) -> np.ndarray:
        chunk_index, file_index, from_timestamp, to_timestamp = self._episode_video_metadata[episode_index][video_key]
        # LeRobot v3 stores per-episode timestamps starting from zero, while the
        # episode metadata stores the video's absolute timestamp span inside the mp4.
        local_timestamp = from_timestamp + float(timestamp)
        local_index = round(local_timestamp * self._fps)
        max_index = max(0, round(to_timestamp * self._fps) - 1)
        local_index = min(local_index, max_index)
        return self._read_video_frame(video_key, chunk_index, file_index, local_index)

    def __len__(self) -> int:
        if self._row_indices is not None:
            return len(self._row_indices)
        return len(self._hf_dataset)

    def __getitem__(self, index: SupportsIndex) -> dict:
        row_index = index.__index__()
        if self._row_indices is not None:
            row_index = self._row_indices[row_index]
        item = self._hf_dataset[row_index]
        global_index = int(item["index"])
        episode_index = int(item["episode_index"])
        task_index = int(item["task_index"])
        timestamp = float(item["timestamp"])

        return {
            "observation.state": np.asarray(item["observation.state"], dtype=np.float32),
            "action": self._action_chunk(global_index, episode_index),
            "observation.images.cam_high": self._video_frame_for_episode(
                "observation.images.cam_high", episode_index, timestamp
            ),
            "observation.images.cam_left_wrist": self._video_frame_for_episode(
                "observation.images.cam_left_wrist", episode_index, timestamp
            ),
            "observation.images.cam_right_wrist": self._video_frame_for_episode(
                "observation.images.cam_right_wrist", episode_index, timestamp
            ),
            "task": self._task_map[task_index],
        }


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __len__(self) -> int:
        """Number of batches in one epoch."""
        ...

    def set_epoch(self, epoch: int) -> None: ...

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def _local_roots(root: str | pathlib.Path) -> list[pathlib.Path]:
    paths = os.fspath(root).replace(os.pathsep, ",").split(",")
    if not all(path.strip() for path in paths):
        raise ValueError("Expected non-empty local dataset roots")
    return [pathlib.Path(path.strip()).expanduser() for path in paths]


@dataclasses.dataclass(frozen=True)
class _V3Episode:
    start: int
    stop: int
    tasks: dict[int, str]
    fps: float
    # Each video may have a different file and time interval within the file.
    videos: dict[str, tuple[pathlib.Path, float, float]]


def _read_v3_frame(path: pathlib.Path, frame_index: int, fps: float) -> np.ndarray:
    import av

    # Seek to the preceding keyframe. No open containers are inherited or pickled by workers.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        origin = stream.start_time or 0
        container.seek(origin + int(frame_index / fps / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            index = round((frame.pts - origin) * stream.time_base * fps)
            if index == frame_index:
                return frame.to_ndarray(format="rgb24")
            if index > frame_index:
                break
    raise ValueError(f"Missing video frame {frame_index} in {path}")


class LocalLeRobotV3Dataset(torch.utils.data.Dataset):
    """Local v3 vector and video data, concatenated in root order with unique episode IDs.

    Both sample indices and Pi3X episode numbers refer to the unfiltered concatenation.
    Task IDs and video timestamps are resolved within their original root and episode.
    """

    def __init__(
        self,
        root: str | pathlib.Path,
        *,
        action_horizon: int,
        selected_video_keys: Sequence[str] = (),
        agent_camera_keys: tuple[str, ...] = (),
        wrist_camera_key: str = "observation.images.wrist_right",
        predecoded_video_cache_root: str | pathlib.Path | None = None,
        calibration_path: str | pathlib.Path | None = None,
        prompt_from_task: bool = False,
    ):
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        self._offsets = np.arange(action_horizon)
        self._prompt_from_task = prompt_from_task
        self._episodes: list[_V3Episode] = []
        self._agents = agent_camera_keys
        self._wrist = wrist_camera_key
        if self._agents:
            if len(set(self._agents)) != len(self._agents) or self._wrist in self._agents:
                raise ValueError("Expected distinct AgentView and wrist camera keys")
            other_keys = tuple(
                key for key in selected_video_keys or (self._wrist,)
                if key not in self._agents and key.split(".")[-1].split("_")[0] != "agent"
            )
            selected_video_keys = (*self._agents, *other_keys)
        roots = _local_roots(root)
        parts = [self._load_root(path, selected_video_keys) for path in roots]
        self.actions, self.states, self.task_indices, self._timestamps = (
            np.concatenate(columns) for columns in zip(*parts, strict=True)
        )
        lengths = [episode.stop - episode.start for episode in self._episodes]
        self.episode_indices = np.repeat(np.arange(len(lengths)), lengths)
        self._rgb = openarm_cache.FrameCache(predecoded_video_cache_root) if predecoded_video_cache_root else None
        # Fix the RGB/K convention for the lifetime of the dataset, including spawned workers.
        self._cached = {
            key
            for key in self._episodes[0].videos
            if self._rgb and (self._rgb.root / f"{key.split('.')[-1]}.npy").is_file()
        }
        self._calibration = {}
        if self._agents:
            path = (
                pathlib.Path(calibration_path).expanduser() if calibration_path else roots[0] / "meta/calibration.npz"
            )
            if calibration_path or path.is_file():
                if len(roots) > 1 and not calibration_path:
                    raise ValueError("Provide one concatenated calibration_path for multiple OpenArm roots")
                self._load_calibration(path, roots[0])

    def _load_calibration(self, path: pathlib.Path, root: pathlib.Path):
        features = json.loads((root / "meta/info.json").read_text())["features"]
        with np.load(path, allow_pickle=False) as archive:
            for key in (*self._agents, self._wrist):
                if key not in self._episodes[0].videos:
                    continue
                role = key.split(".")[-1]
                intrinsic = openarm_cache.intrinsics(
                    archive,
                    role,
                    len(self._episodes),
                    source_hw=openarm_cache.video_hw(features[key]),
                    cached=key in self._cached,
                )
                poses = np.asarray(archive[f"T_{role}"], dtype=np.float32)
                count = len(self) if key == self._wrist else len(self._episodes)
                if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
                    raise ValueError(f"Expected finite T_{role} with shape [{count},4,4] in {path}")
                self._calibration[key] = intrinsic, poses

    def _frame_indices(self, episode: _V3Episode, key: str, timestamp):
        _, start, stop = episode.videos[key]
        return np.clip(
            np.rint((start + timestamp) * episode.fps), round(start * episode.fps), round(stop * episode.fps) - 1
        )

    def iter_video_frames(self, key: str) -> Iterator[tuple[int, np.ndarray]]:
        """Decode each shared MP4 once, in presentation order, yielding its global parquet rows."""
        import av

        files = {}
        for episode in self._episodes:
            path, start, _ = episode.videos[key]
            files.setdefault(path, []).append((start, episode))
        for path, intervals in files.items():
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                origin = stream.start_time or 0
                frames = iter(container.decode(stream))
                for _, episode in sorted(intervals, key=lambda pair: pair[0]):
                    timestamps = self._timestamps[episode.start : episode.stop].astype(np.float64)
                    indices = self._frame_indices(episode, key, timestamps)
                    for row, target in enumerate(indices, episode.start):
                        for frame in frames:
                            index = round((frame.pts - origin) * stream.time_base * episode.fps)
                            if index >= target:
                                break
                        else:
                            raise ValueError(f"Truncated video {path} at row {row}")
                        if index != target:
                            raise ValueError(f"Missing or repeated frame {target} in {path} at row {row}")
                        yield row, frame.to_ndarray(format="rgb24")

    def _load_root(
        self, root: pathlib.Path, selected_video_keys: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import pyarrow.dataset as ds

        info = json.loads((root / "meta/info.json").read_text())
        if info["codebase_version"] != "v3.0":
            raise ValueError(f"{root}: expected LeRobot v3.0")
        fps = float(info["fps"])
        available = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
        keys = selected_video_keys or available
        if missing := set(keys) - set(available):
            raise ValueError(f"{root}: selected_video_keys not found in dataset metadata: {sorted(missing)}")
        video_path = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        # LeRobot stores prompts as the pandas index. Some exporters use a regular column.
        tasks = pd.read_parquet(root / "meta/tasks.parquet")
        task_map = dict(zip(tasks["task_index"], tasks.get("task", tasks.index), strict=True))

        columns = ["episode_index", "dataset_from_index", "dataset_to_index"]
        for key in keys:
            columns.extend(
                f"videos/{key}/{field}" for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            )
        episodes = ds.dataset(root / "meta/episodes", format="parquet").to_table(columns=columns)
        data = (
            ds.dataset(root / "data", format="parquet")
            .to_table(columns=["index", "episode_index", "task_index", "timestamp", "observation.state", "action"])
            .sort_by("index")
        )
        if (
            not len(data)
            or len(data) != info.get("total_frames", len(data))
            or not np.array_equal(data["index"].to_numpy(), np.arange(len(data)))
        ):
            raise ValueError(f"{root}: missing or inconsistent global indices")

        offset = self._episodes[-1].stop if self._episodes else 0
        episode_ids = data["episode_index"].to_numpy()
        cursor = 0
        for row in episodes.sort_by("dataset_from_index").to_pylist():
            start, stop = row["dataset_from_index"], row["dataset_to_index"]
            if (
                start != cursor
                or not start < stop <= len(data)
                or not np.all(episode_ids[start:stop] == row["episode_index"])
            ):
                raise ValueError(f"{root}: inconsistent bounds for episode {row['episode_index']}")
            videos = {}
            for key in keys:
                prefix = f"videos/{key}/"
                path = video_path.format(
                    video_key=key, chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"]
                )
                first, end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
                if not 0 <= round(first * fps) < round(end * fps):
                    raise ValueError(
                        f"{root}: empty or invalid video interval for {key}, episode {row['episode_index']}"
                    )
                videos[key] = (root / path, first, end)
            self._episodes.append(_V3Episode(offset + start, offset + stop, task_map, fps, videos))
            cursor = stop
        if cursor != len(data):
            raise ValueError(f"{root}: episode ranges do not cover all frames")

        def vectors(key: str) -> np.ndarray:
            column = data[key].combine_chunks()
            if column.null_count or not np.all(column.value_lengths().to_numpy() == len(column[0])):
                raise ValueError(f"{root}: inconsistent {key} dimensions")
            return column.flatten().to_numpy().reshape(len(data), -1)

        return (
            vectors("action"),
            vectors("observation.state"),
            data["task_index"].to_numpy(),
            data["timestamp"].to_numpy(),
        )

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, index: SupportsIndex) -> dict:
        i = index.__index__()
        episode_index = int(self.episode_indices[i])
        if i < 0:
            i += len(self)
        episode = self._episodes[episode_index]
        task_index = int(self.task_indices[i])
        task = episode.tasks[task_index]
        # Advanced indexing gives DeltaActions its own writable copy, even for padded chunks.
        action_rows = np.minimum(i + self._offsets, episode.stop - 1)
        item = {
            "index": i,
            "episode_index": episode_index,
            "frame_index": i - episode.start,
            "timestamp": float(self._timestamps[i]),
            "task_index": task_index,
            "task": task,
            "observation.state": self.states[i].astype(np.float32),
            "action": self.actions[action_rows].astype(np.float32, copy=False),
        }
        if self._prompt_from_task:
            item["prompt"] = task
        # DataLoader seeds Python random independently in each worker.
        selected = None
        if self._agents:
            selected = self._agents[0] if len(self._agents) == 1 else random.choice(self._agents)
            item["agent_cam_name"] = selected.split(".")[-1]
            item["total_frames"] = len(self)
        for key, (path, _, _) in episode.videos.items():
            if key in self._agents and key != selected:
                continue
            output = "observation.images.agent_selected" if key == selected else key
            if key in self._cached:
                frames = self._rgb.open(key.split(".")[-1], 3, np.uint8, length=len(self))
                item[output] = np.array(frames[i], copy=True)
            else:
                frame = self._frame_indices(episode, key, item["timestamp"])
                item[output] = _read_v3_frame(path, int(frame), episode.fps)
            if key in self._calibration:
                intrinsic, poses = self._calibration[key]
                camera = "agent" if key == selected else "wrist"
                item[f"{camera}_intrinsic"] = intrinsic[episode_index].copy()
                item[f"{camera}_extrinsic"] = poses[episode_index if key == selected else i].copy()
        return item


class LocalLeRobotDataset(lerobot_dataset.LeRobotDataset):
    """LeRobotDataset variant for local datasets with legacy parquet metadata.

    Some locally generated LeRobot datasets embed Hugging Face parquet metadata
    with legacy feature tags like `_type: "List"`, which newer `datasets`
    versions reject. Pandas can still read those files correctly, so this class
    rebuilds the HF dataset from pandas DataFrames while keeping the rest of the
    LeRobot video loading path unchanged.
    """

    def load_hf_dataset(self) -> hf_datasets.Dataset:
        try:
            if self.episodes is None:
                hf_dataset = hf_datasets.load_dataset("parquet", data_dir=str(self.root / "data"), split="train")
            else:
                files = [str(self.root / self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes]
                hf_dataset = hf_datasets.load_dataset("parquet", data_files=files, split="train")
            hf_dataset.set_transform(lerobot_dataset.hf_transform_to_torch)
            return hf_dataset
        except Exception as exc:
            logging.warning("Falling back to pandas LeRobot parquet loader for %s: %s", self.root, exc)

        if self.episodes is None:
            files = sorted((self.root / "data").glob("chunk-*/episode_*.parquet"))
            if not files:
                files = sorted((self.root / "data").glob("chunk-*/file-*.parquet"))
        else:
            files = [self.root / self.meta.get_data_file_path(ep_idx) for ep_idx in self.episodes]

        if not files:
            raise FileNotFoundError(f"No parquet episode files found under {self.root / 'data'}")

        frames = [pd.read_parquet(path) for path in files]
        for frame in frames:
            for column in frame.columns:
                values = frame[column].dropna()
                if len(values) == 0:
                    continue
                if isinstance(values.iloc[0], np.ndarray):
                    frame[column] = frame[column].map(lambda value: value.tolist())
        hf_dataset = hf_datasets.Dataset.from_pandas(pd.concat(frames, ignore_index=True), preserve_index=False)
        hf_dataset.set_transform(lerobot_dataset.hf_transform_to_torch)
        return hf_dataset


class SelectiveVideoLocalLeRobotDataset(LocalLeRobotDataset):
    """LeRobot dataset variant that decodes only a configured subset of videos."""

    def __init__(self, *args, selected_video_keys: Sequence[str], **kwargs):
        super().__init__(*args, **kwargs)
        selected_video_keys = tuple(selected_video_keys)
        missing_keys = sorted(set(selected_video_keys) - set(self.meta.video_keys))
        if missing_keys:
            raise ValueError(f"selected_video_keys not found in dataset metadata: {missing_keys}")
        self._selected_video_keys = selected_video_keys

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self._selected_video_keys:
            if query_indices is not None and key in query_indices:
                timestamps = self.hf_dataset.select(query_indices[key])["timestamp"]
                query_timestamps[key] = torch.stack(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]
        return query_timestamps

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        item = {}
        for vid_key in self._selected_video_keys:
            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = lerobot_dataset.decode_video_frames(
                video_path,
                query_timestamps[vid_key],
                self.tolerance_s,
                self.video_backend,
            )
            item[vid_key] = frames.squeeze(0)
        return item

    def __getitem__(self, idx) -> dict:
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        current_ts = item["timestamp"].item()
        query_timestamps = self._get_query_timestamps(current_ts, query_indices)
        video_frames = self._query_videos(query_timestamps, ep_idx)
        item = {**video_frames, **item}

        if self.image_transforms is not None:
            for cam in self._selected_video_keys:
                item[cam] = self.image_transforms(item[cam])

        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks[task_idx]
        return item


def _load_predecoded_video_array(npy_path: pathlib.Path) -> np.ndarray:
    cache_key = str(npy_path)
    array = _PREDECODED_VIDEO_ARRAY_CACHE.get(cache_key)
    if array is None:
        array = np.load(npy_path, mmap_mode="r")
        _PREDECODED_VIDEO_ARRAY_CACHE[cache_key] = array
    return array


class PredecodedVideoLocalLeRobotDataset(SelectiveVideoLocalLeRobotDataset):
    """LeRobot dataset variant that serves selected videos from predecoded `.npy` arrays."""

    def __init__(self, *args, predecoded_video_cache_root: str | pathlib.Path, **kwargs):
        super().__init__(*args, **kwargs)
        self._predecoded_video_cache_root = pathlib.Path(predecoded_video_cache_root)

    def _cache_file_for_video(self, ep_idx: int, vid_key: str) -> pathlib.Path:
        rel_video_path = pathlib.Path(self.meta.get_video_file_path(ep_idx, vid_key))
        return self._predecoded_video_cache_root / rel_video_path.with_suffix(".npy")

    def _load_cached_frame(self, cache_file: pathlib.Path, frame_index: int) -> torch.Tensor:
        frames = _load_predecoded_video_array(cache_file)
        if frame_index < 0 or frame_index >= frames.shape[0]:
            raise IndexError(f"Frame index {frame_index} out of bounds for cached video {cache_file}")
        return torch.from_numpy(np.asarray(frames[frame_index]))

    def __getitem__(self, idx) -> dict:
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()
        current_frame_index = int(item["frame_index"].item())

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        video_frames: dict[str, torch.Tensor] = {}
        fallback_video_keys: list[str] = []
        for vid_key in self._selected_video_keys:
            cache_file = self._cache_file_for_video(ep_idx, vid_key)
            if cache_file.is_file():
                video_frames[vid_key] = self._load_cached_frame(cache_file, current_frame_index)
            else:
                fallback_video_keys.append(vid_key)
                cache_key = str(cache_file)
                if cache_key not in _MISSING_PREDECODED_VIDEO_CACHE_FILES:
                    logging.warning(
                        "Missing predecoded cache file for %s episode=%s view=%s; falling back to video decode",
                        self.repo_id,
                        ep_idx,
                        vid_key,
                    )
                    _MISSING_PREDECODED_VIDEO_CACHE_FILES.add(cache_key)

        if fallback_video_keys:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            for vid_key in fallback_video_keys:
                video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
                frames = lerobot_dataset.decode_video_frames(
                    video_path,
                    query_timestamps[vid_key],
                    self.tolerance_s,
                    self.video_backend,
                )
                video_frames[vid_key] = frames.squeeze(0)

        item = {**video_frames, **item}

        if self.image_transforms is not None:
            for cam in self._selected_video_keys:
                item[cam] = self.image_transforms(item[cam])

        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks[task_idx]
        return item


def _filter_idle_starts(
    dataset: lerobot_dataset.LeRobotDataset | LocalLeRobotV3Dataset, data_config: _config.DataConfig
) -> IdleFilteredDataset:
    cfg = data_config.idle_filter
    if isinstance(dataset, LocalLeRobotV3Dataset):
        # Restoring a first row for every empty episode would leak held-out episodes.
        if cfg.precomputed_indices_path is not None:
            return IdleFilteredDataset(dataset, load_precomputed_indices(cfg.precomputed_indices_path, len(dataset)))
        indices = compute_active_indices(dataset.actions, dataset.episode_indices, cfg, states=dataset.states)
        return IdleFilteredDataset(dataset, indices)

    columns = ["episode_index"]
    action_key = data_config.action_sequence_keys[0]
    if cfg.precomputed_indices_path is None:
        columns.append(action_key)
        if cfg.state_fallback:
            columns.append("observation.state")

    # Bypass LeRobot's per-sample transform and video queries. Leave the original HF view intact.
    table = dataset.hf_dataset.select_columns(columns).with_format("arrow")[:]

    def vectors(key: str) -> np.ndarray | None:
        if key not in columns:
            return None
        column = table[key].combine_chunks()
        if hasattr(column.type, "list_size"):  # LeRobot fixed-size vectors
            return column.flatten().to_numpy().reshape(len(column), column.type.list_size)
        return np.asarray(column.to_pylist())

    indices = compute_active_indices(
        vectors(action_key), table["episode_index"].to_numpy(), cfg, states=vectors("observation.state")
    )
    dataset.idle_filter_action_view = dataset.hf_dataset.select_columns(
        list(data_config.action_sequence_keys)
    ).with_format("arrow")
    return IdleFilteredDataset(dataset, indices)


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    if data_config.local_dataset_root:
        roots = _local_roots(data_config.local_dataset_root)
        info_path = roots[0] / "meta/info.json"
        if len(roots) > 1 or (
            info_path.exists() and json.loads(info_path.read_text()).get("codebase_version") == "v3.0"
        ):
            local = LocalLeRobotV3Dataset(
                data_config.local_dataset_root,
                action_horizon=action_horizon,
                selected_video_keys=data_config.selected_video_keys,
                agent_camera_keys=data_config.agent_camera_keys,
                wrist_camera_key=data_config.wrist_camera_key,
                predecoded_video_cache_root=data_config.predecoded_video_cache_root,
                calibration_path=data_config.calibration_path,
                prompt_from_task=data_config.prompt_from_task,
            )
            dataset = _filter_idle_starts(local, data_config) if data_config.idle_filter.enabled else local
            if data_config.task_indices:
                tasks = (
                    local.task_indices[dataset.indices]
                    if isinstance(dataset, IdleFilteredDataset)
                    else local.task_indices
                )
                rows = np.flatnonzero(np.isin(tasks, data_config.task_indices))
                if not len(rows):
                    raise ValueError(f"No rows matched task_indices={data_config.task_indices}")
                return torch.utils.data.Subset(dataset, rows)
            return dataset

    if data_config.agent_camera_keys:
        raise ValueError("OpenArm camera sampling requires a local LeRobot v3.0 root (OPENARM_DATASET_DIR)")
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if is_robotwin_lerobot_v3(repo_id):
        return RobotwinLeRobotV3Dataset(
            repo_id,
            action_horizon=action_horizon,
            task_indices=data_config.task_indices,
        )

    dataset_root = pathlib.Path(data_config.local_dataset_root).expanduser() if data_config.local_dataset_root else None
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=dataset_root)
    if data_config.selected_video_keys:
        logging.info("Restricting decoded video keys for %s to %s", repo_id, tuple(data_config.selected_video_keys))

    episodes = None
    if data_config.task_indices:
        missing_task_indices = sorted(set(data_config.task_indices) - set(dataset_meta.tasks))
        if missing_task_indices:
            raise ValueError(f"task_indices not found in dataset metadata: {missing_task_indices}")

        allowed_tasks = {dataset_meta.tasks[int(task_index)] for task_index in data_config.task_indices}
        episodes = [
            episode_index
            for episode_index, episode in dataset_meta.episodes.items()
            if any(task in allowed_tasks for task in episode.get("tasks", []))
        ]
        if not episodes:
            raise ValueError(f"No episodes matched task_indices={tuple(data_config.task_indices)} for {repo_id}")
        logging.info(
            "Filtering %s to task_indices=%s (%s episodes)",
            repo_id,
            tuple(data_config.task_indices),
            len(episodes),
        )

    # LeRobot's default video backend is torchcodec which requires system FFmpeg
    # shared libs (libavutil etc.). pyav is a self-contained pip wheel and works
    # with the same outputs. This only affects datasets stored as video (e.g.
    # RoboTwin / real robot); image-only datasets like LIBERO are unaffected.
    # LocalLeRobotDataset is intentionally selected only for configs that set a
    # local dataset root, so real-robot parquet quirks stay on the real-robot path.
    dataset_kwargs = {
        "root": dataset_root,
        "episodes": episodes,
        "delta_timestamps": {
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
        "video_backend": data_config.video_backend or "pyav",
    }
    if dataset_root is not None and data_config.selected_video_keys:
        cache_root = data_config.predecoded_video_cache_root
        if cache_root is not None and pathlib.Path(cache_root).exists():
            logging.info("Using predecoded video cache for %s from %s", repo_id, cache_root)
            dataset = PredecodedVideoLocalLeRobotDataset(
                data_config.repo_id,
                selected_video_keys=data_config.selected_video_keys,
                predecoded_video_cache_root=cache_root,
                **dataset_kwargs,
            )
        else:
            if cache_root is not None:
                logging.warning(
                    "Predecoded video cache root %s does not exist for %s; falling back to direct video decode",
                    cache_root,
                    repo_id,
                )
            dataset = SelectiveVideoLocalLeRobotDataset(
                data_config.repo_id,
                selected_video_keys=data_config.selected_video_keys,
                **dataset_kwargs,
            )
    else:
        dataset_cls = LocalLeRobotDataset if dataset_root is not None else lerobot_dataset.LeRobotDataset
        dataset = dataset_cls(data_config.repo_id, **dataset_kwargs)

    if data_config.idle_filter.enabled:
        dataset = _filter_idle_starts(dataset, data_config)

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats
    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
    # import pdb;  pdb.set_trace()
    # tp = dataset.__getitem__(0)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._epoch = 0

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        # DDP ranks share the sampler seed, but need independent camera draws.
        rank = torch.distributed.get_rank() if framework == "pytorch" and torch.distributed.is_initialized() else 0
        generator.manual_seed(seed + rank)
        prefetch_factor = int(os.environ.get("OPENPI_DATALOADER_PREFETCH_FACTOR", "4")) if num_workers > 0 else None
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor,
            pin_memory=framework == "pytorch" and torch.cuda.is_available(),
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __len__(self):
        """Microbatches per complete sampler epoch, even for an infinite stream."""
        return len(self._data_loader)

    def set_epoch(self, epoch: int):
        self._epoch = epoch
        if hasattr(self._data_loader.sampler, "set_epoch"):
            self._data_loader.sampler.set_epoch(epoch)

    def __iter__(self):
        num_items = 0
        if not len(self):
            raise ValueError("Sampler has fewer samples than the local batch size")
        while self._num_batches is None or num_items < self._num_batches:
            for batch in self._data_loader:
                num_items += 1
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
            self.set_epoch(self._epoch + 1)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __len__(self):
        if isinstance(self._data_loader, RLDSDataLoader):
            raise TypeError("Streaming RLDS data has no sampler epoch")
        return len(self._data_loader)

    def set_epoch(self, epoch: int):
        if hasattr(self._data_loader, "set_epoch"):
            self._data_loader.set_epoch(epoch)

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
