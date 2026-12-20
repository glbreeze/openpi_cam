"""Exercise the local v3 training path with tiny, lossless, shared-episode MP4s."""

import dataclasses
import json
import os
from pathlib import Path
import subprocess

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from openpi import transforms
from openpi.models import model
from openpi.policies import openarm_policy
from openpi.training import config
from openpi.training import data_loader
from openpi.training.idle_filter import IdleFilterConfig
from openpi.training.idle_filter import IdleFilteredDataset

ROLES = ("wrist_left", "wrist_right", "agent", "agent_2", "agent_3", "agent_4", "agent_5")
KEYS = tuple(f"observation.images.{role}" for role in ROLES)
SELECTED = (KEYS[-1], KEYS[0], KEYS[1])
FEATURE_NAMES = tuple(
    f"{side}_{motor}.pos" for side in ("left", "right") for motor in (*(f"joint_{i}" for i in range(1, 8)), "gripper")
)
BASELINE = "pi05_openarm_real_robot_baseline"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _write_video(path, count, camera, root_id):
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264rgb", rate=30, options={"crf": "0", "g": "5"})
        stream.width, stream.height, stream.pix_fmt = 24, 16, "rgb24"
        for i in range(count):
            rgb = np.full((16, 24, 3), (root_id, camera, i), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        container.mux(stream.encode())


def _write_root(root, root_id, lengths):
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    features = {key: {"dtype": "video", "shape": [16, 24, 3]} for key in KEYS}
    for key in ("observation.state", "action"):
        features[key] = {"dtype": "float32", "shape": [16], "names": FEATURE_NAMES}
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_frames": sum(lengths),
        "features": features,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    tasks = pa.table({"task_index": [1, 0], "task": [f"place {root_id}", f"pick {root_id}"]})
    if root_id == 1:
        tasks.to_pandas().set_index("task").to_parquet(root / "meta/tasks.parquet")
    else:
        pq.write_table(tasks, root / "meta/tasks.parquet")
    for cam, key in enumerate(KEYS):
        _write_video(root / f"videos/{key}/chunk-001/file-002.mp4", sum(lengths) + cam, cam, root_id)

    episodes, rows = [], []
    for episode, length in enumerate(lengths):
        start = len(rows)
        meta = {"episode_index": episode, "dataset_from_index": start, "dataset_to_index": start + length}
        for cam, key in enumerate(KEYS):
            prefix = f"videos/{key}/"
            meta[prefix + "chunk_index"] = 1
            meta[prefix + "file_index"] = 2
            meta[prefix + "from_timestamp"] = (start + cam) / 30
            meta[prefix + "to_timestamp"] = (start + cam + length) / 30
        episodes.append(meta)
        for t in range(length):
            action = np.full(16, root_id + 10 * episode, dtype=np.float32)
            if episode == 0:
                action[0] += t / 100
                action[7] += 0.75 * (t >= 1)
                action[8] -= 0.5 * (t >= 16)
                action[15] += 1.0 * (t >= 18)
            rows.append(
                {
                    "index": len(rows),
                    "episode_index": episode,
                    "task_index": episode,
                    "frame_index": t,
                    "timestamp": t / 30,
                    "action": action,
                    "observation.state": action + t + 1,
                }
            )
    pq.write_table(pa.Table.from_pylist(episodes[::-1]), root / "meta/episodes/chunk-000/file-000.parquet")
    # Deliberately interleave episodes across shards and reverse physical row order.
    for i in range(2):
        pq.write_table(pa.Table.from_pylist(rows[i::2][::-1]), root / f"data/chunk-000/file-{i:03d}.parquet")
    return root


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("thor")
    return _write_root(root / "a", 1, (20, 4)), _write_root(root / "b", 2, (20,))


def _data(root, **kwargs):
    return config.DataConfig(
        repo_id="thor",
        local_dataset_root=str(root),
        selected_video_keys=SELECTED,
        action_sequence_keys=("action",),
        prompt_from_task=True,
        **kwargs,
    )


def test_shared_video_and_selective_decode(roots, monkeypatch):
    root, _ = roots
    all_views = data_loader.LocalLeRobotV3Dataset(root, action_horizon=4)
    assert set(all_views[0]).issuperset(KEYS)
    opened = []
    av_open = av.open

    def record(path):
        opened.append(Path(path).parents[1].name)
        return av_open(path)

    monkeypatch.setattr(av, "open", record)
    dataset = data_loader.create_torch_dataset(_data(root), 4, None)
    assert isinstance(dataset, data_loader.LocalLeRobotV3Dataset)
    assert len(dataset) == 24
    item = dataset[20]
    assert opened == list(SELECTED)
    assert item["prompt"] == "place 1"
    assert item["frame_index"] == 0
    for key in SELECTED:
        cam = KEYS.index(key)
        np.testing.assert_array_equal(item[key][0, 0], [1, cam, 20 + cam])
    np.testing.assert_allclose(dataset[18]["action"][:, 0], [1.18, 1.19, 1.19, 1.19])
    assert dataset[0]["prompt"] == "pick 1"
    with pytest.raises(ValueError, match="selected_video_keys"):
        data_loader.LocalLeRobotV3Dataset(root, action_horizon=1, selected_video_keys=("missing",))


def test_custom_camera_without_unused_video_metadata(tmp_path):
    root = _write_root(tmp_path / "custom", 1, (4,))
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.read_table(path)
    # Keep all seven features declared, but only store metadata for the requested three.
    requested = (KEYS[3], KEYS[0], KEYS[1])
    columns = [k for k in episodes.column_names if not k.startswith("videos/") or k.split("/")[1] in requested]
    pq.write_table(episodes.select(columns), path)
    train = config.get_config(BASELINE)
    factory = dataclasses.replace(train.data, local_dataset_root=str(root), base_camera_key=KEYS[3])
    cfg = factory.create(tmp_path, train.model)
    dataset = data_loader.create_torch_dataset(cfg, 3, train.model)
    item = transforms.compose([*cfg.repack_transforms.inputs, *cfg.data_transforms.inputs])(dataset[0])
    np.testing.assert_array_equal(item["image"]["base_0_rgb"][0, 0], [1, 3, 3])


@pytest.mark.parametrize("separator", [",", os.pathsep])
def test_multiple_roots(roots, separator):
    cfg = _data(separator.join(map(str, roots)))
    dataset = data_loader.create_torch_dataset(cfg, 3, None)
    assert len(dataset) == 44
    np.testing.assert_array_equal(dataset[23]["action"], np.full((3, 16), 11))
    assert dataset[24]["prompt"] == "pick 2"
    assert dataset[24]["episode_index"] == 2
    np.testing.assert_array_equal(dataset[24][KEYS[0]][0, 0], [2, 0, 0])
    np.testing.assert_allclose(dataset[-1]["action"][:, 0], [2.19] * 3)
    subset = data_loader.create_torch_dataset(dataclasses.replace(cfg, task_indices=(1,)), 3, None)
    assert len(subset) == 4
    assert subset[0]["prompt"] == "place 1"


def test_filter_without_decoding(roots, monkeypatch, tmp_path):
    # Put the single-episode root first so adjacent episodes both have local ID zero.
    cfg = _data(",".join(map(str, reversed(roots))), idle_filter=config.get_config(BASELINE).data.idle_filter)
    with monkeypatch.context() as patch:
        patch.setattr(av, "open", lambda *_: pytest.fail("decoded while filtering"))
        dataset = data_loader.create_torch_dataset(cfg, 4, None)
        assert isinstance(dataset, IdleFilteredDataset)
        np.testing.assert_array_equal(dataset.indices, np.r_[1:18, 21:38, 40])
        path = tmp_path / "keep.json"
        path.write_text(json.dumps({"total_frames": 44, "active_indices": [19, 20, 42]}))
        keep = IdleFilterConfig(enabled=True, precomputed_indices_path=str(path))
        precomputed = data_loader.create_torch_dataset(dataclasses.replace(cfg, idle_filter=keep), 4, None)
        np.testing.assert_array_equal(precomputed.indices, [19, 20, 42])
        path.write_text(json.dumps({"total_frames": 44, "active_indices": [19]}))
        split = data_loader.create_torch_dataset(dataclasses.replace(cfg, idle_filter=keep), 4, None)
        np.testing.assert_array_equal(split.indices, [19])
    np.testing.assert_allclose(dataset[16]["action"][:, 0], [2.17, 2.18, 2.19, 2.19])
    np.testing.assert_allclose(precomputed[0]["action"][:, 0], [2.19] * 4)
    assert precomputed[1]["prompt"] == "pick 1"


def test_runtime_quality_parity(roots):
    # Use the runtime's own interpreter so its optional robot dependencies stay out of openpi.
    runtime = PROJECT_ROOT.parent.parent / "openarm-runtime"
    python = runtime / ".venv/bin/python"
    if not python.exists():
        pytest.skip("openarm-runtime checkout with its environment is unavailable")
    cfg = _data(",".join(map(str, roots)), idle_filter=config.get_config(BASELINE).data.idle_filter)
    dataset = data_loader.create_torch_dataset(cfg, 4, None)
    script = """
import json, sys
from openarm_runtime.collection.quality import compute_active_indices, OPENARM_THRESHOLDS
from openarm_runtime.contracts import FEATURE_NAMES
from openarm_runtime.configuration import CAMERA_ROLES
actions = json.load(sys.stdin)
print(json.dumps([compute_active_indices(actions, [0]*20 + [1]*4 + [2]*20).tolist(),
                  OPENARM_THRESHOLDS, FEATURE_NAMES, CAMERA_ROLES]))
"""
    result = subprocess.run(
        [python, "-B", "-c", script],
        cwd=runtime,
        check=True,
        text=True,
        capture_output=True,
        input=json.dumps(dataset.base_dataset.actions.tolist()),
    )
    indices, thresholds, features, roles = json.loads(result.stdout)
    assert tuple(thresholds) == config.OPENARM_IDLE_THRESHOLDS
    assert tuple(features) == FEATURE_NAMES
    assert tuple(roles) == ROLES
    np.testing.assert_array_equal(dataset.indices, indices)


def test_openarm_inputs_and_outputs():
    rgb = np.full((3, 5, 3), (32, 128, 255), dtype=np.uint8)
    data = {
        "observation/state": np.arange(16),
        "observation/base_image": rgb,
        "observation/left_wrist_image": rgb.transpose(2, 0, 1) / 255.0,
        "observation/right_wrist_image": rgb,
        "prompt": b"move",
        "observation/agent_intrinsic": np.eye(3),
        "observation.wrist_extrinsic": np.eye(4),
        "right_wrist_intrinsic": np.eye(3),
        "pi3x_target_xy": np.ones((3, 2, 2, 2)),
        "pi3x_target_logz": np.ones((3, 2, 2, 1)),
        "pi3x_target_conf": np.ones((3, 2, 2, 1)),
    }
    inputs = openarm_policy.OpenArmInputs()(data)
    assert tuple(inputs["image"]) == model.IMAGE_KEYS
    for key in model.IMAGE_KEYS:
        assert inputs["image_mask"][key] is np.True_
        np.testing.assert_array_equal(inputs["image"][key], rgb)
    assert "actions" not in inputs
    assert inputs["state"].dtype == np.float32
    assert inputs["prompt"] == "move"
    for key in ("agent_intrinsic", "wrist_extrinsic", "right_wrist_intrinsic"):
        assert inputs[key].dtype == np.float32
    for key in ("pi3x_target_xy", "pi3x_target_logz", "pi3x_target_conf"):
        assert inputs[key] is data[key]
    padded = np.arange(64).reshape(2, 32)
    output = openarm_policy.OpenArmOutputs()({"actions": padded})
    assert output["actions"].dtype == np.float32
    np.testing.assert_array_equal(output["actions"], padded[:, :16])


@pytest.mark.parametrize("recipe", ["baseline", "cross_attn_fg_distill_stage1", "cross_attn_fg_distill_stage2"])
def test_training_recipes(recipe, roots, tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET_DIR", str(roots[0]))
    monkeypatch.setenv("OPENARM_DATASET_DIR", str(roots[1]))
    train = config.get_config(f"pi05_openarm_real_robot_{recipe}")
    reference = config.get_config("pi05_ur5_real_robot_pytorch_" + recipe + ("" if recipe == "baseline" else "_hard"))
    assert train.model == reference.model
    assert train.lr_schedule == reference.lr_schedule
    assert train.trainable_prefixes == reference.trainable_prefixes
    assert train.num_train_steps == reference.num_train_steps
    assert (train.data.pi3x_targets_root is None) == (recipe == "baseline")
    cfg = train.data.create(tmp_path, train.model)
    assert cfg.local_dataset_root == str(roots[1])
    assert cfg.prompt_from_task
    assert cfg.selected_video_keys == SELECTED
    assert cfg.idle_filter == IdleFilterConfig(
        enabled=True, window_steps=15, action_threshold=((0.5,) * 7 + (1.0,)) * 2
    )


def test_delta_round_trip_and_targets(roots, tmp_path):
    train = config.get_config("pi05_openarm_real_robot_cross_attn_fg_distill_stage1")
    factory = dataclasses.replace(
        train.data, local_dataset_root=",".join(map(str, roots)), pi3x_targets_root=str(tmp_path)
    )
    cfg = factory.create(tmp_path, train.model)
    for cam, key in enumerate(SELECTED):
        subdir = tmp_path / key.split(".")[-1]
        subdir.mkdir()
        values = np.arange(20, dtype=np.float32)[:, None, None, None] + cam * 20
        np.savez(subdir / "episode_000002.npz", xy=np.repeat(values, 2, axis=-1), log_z=values, conf=values)
    dataset = data_loader.create_torch_dataset(cfg, 3, train.model)
    item = dataset[-1]
    absolute = item["action"].copy()
    inputs = transforms.compose([*cfg.repack_transforms.inputs, *cfg.data_transforms.inputs])(item)
    assert inputs["actions"].dtype == np.float32
    expected = absolute.copy()
    expected[:, :7] -= inputs["state"][:7]
    expected[:, 8:15] -= inputs["state"][8:15]
    np.testing.assert_allclose(inputs["actions"], expected)
    np.testing.assert_array_equal(inputs["actions"][:, [7, 15]], absolute[:, [7, 15]])
    np.testing.assert_array_equal(inputs["pi3x_target_xy"][:, 0, 0, 0], [17, 37, 57])
    assert [inputs["image"][key][0, 0, 1] for key in model.IMAGE_KEYS] == [6, 0, 1]
    np.testing.assert_array_equal(dataset[-1]["action"], absolute)
    output = transforms.compose(cfg.data_transforms.outputs)(inputs)
    np.testing.assert_allclose(output["actions"], absolute, atol=2e-6)


def test_dataloader_and_normalization(roots, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    from scripts import compute_norm_stats

    monkeypatch.delenv("OPENARM_DATASET_DIR", raising=False)
    monkeypatch.setenv("DATASET_DIR", str(roots[0]))
    train = config.get_config(BASELINE)
    cfg = train.data.create(tmp_path, train.model)
    raw = data_loader.create_torch_dataset(cfg, 3, train.model)
    # Access a frame in the parent before spawning the worker.
    assert raw[0]["index"] == 1
    dataset = data_loader.transform_dataset(raw, cfg, skip_norm_stats=True)
    loader = data_loader.TorchDataLoader(dataset, local_batch_size=2, num_workers=1, num_batches=1, framework="pytorch")
    batch = next(iter(loader))
    observation = model.Observation.from_dict(batch)
    assert observation.images["base_0_rgb"].shape == (2, 3, 224, 224)
    assert observation.state.shape == (2, train.model.action_dim)
    assert batch["actions"].shape == (2, 3, train.model.action_dim)
    assert batch["actions"].dtype == torch.float32
    norm_loader, count = compute_norm_stats.create_torch_dataloader(cfg, 3, 2, train.model, num_workers=0)
    assert count == len(raw) // 2
    stats = next(iter(norm_loader))
    np.testing.assert_allclose(stats["state"], batch["state"][:, :16])
    np.testing.assert_allclose(stats["actions"], batch["actions"][:, :, :16])
