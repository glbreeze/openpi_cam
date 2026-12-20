"""Exercise OpenArm v1 with real lossless MP4s, global caches and small CPU vision modules."""

import dataclasses
import importlib.util
import json
import pickle
import random
import subprocess
import sys
from types import SimpleNamespace

import av
import numpy as np
from openpi_client import image_tools
import pytest
import torch
from torch import nn

from openpi import transforms
from openpi.models import model
from openpi.models_pytorch import gemma_pytorch as gemma
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import preprocessing_pytorch
from openpi.models_pytorch.layers.point_head import PointHead
from openpi.policies import openarm_policy
from openpi.shared import normalize
from openpi.training import config
from openpi.training import data_loader
from openpi.training.openarm_v3_dataset_test import PROJECT_ROOT
from openpi.training.openarm_v3_dataset_test import ROLES
from openpi.training.openarm_v3_dataset_test import _write_root

CAMERAS = ("agent", "agent_3", "agent_5", "wrist_right")
KEYS = tuple(f"observation.images.{role}" for role in CAMERAS)
PIXEL = np.array([[0.35, 0, 0], [0, 0.35, 28], [0, 0, 1]], np.float32)
RAW = np.array([[500, 0, 310], [0, 510, 230], [0, 0, 1]], np.float32)
PREFIX = "pi05_openarm_v1_"


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    base = tmp_path_factory.mktemp("openarm_v1")
    root = _write_root(base / "dataset", 1, (2, 3))
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    calibration = {}
    for key, role in zip(KEYS, CAMERAS, strict=True):
        cam = ROLES.index(role)
        info["features"][key]["shape"] = [480, 640, 3]
        # Include leading frames outside the episode intervals, as in the v3 fixture.
        with av.open(str(root / f"videos/{key}/chunk-001/file-002.mp4"), "w") as container:
            stream = container.add_stream("libx264rgb", rate=30, options={"crf": "0", "preset": "ultrafast"})
            stream.width, stream.height, stream.pix_fmt = 640, 480, "rgb24"
            for index in range(5 + cam):
                rgb = np.full((480, 640, 3), (10, cam, index), np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            container.mux(stream.encode())
        wrist = role == "wrist_right"
        matrices = np.stack([RAW, RAW])
        matrices[:, 0, 0] += cam + np.arange(2)
        calibration[f"K_{role}"] = matrices[0] if wrist else matrices
        if role == "agent_3":
            calibration[f"K_224_{role}"] = PIXEL @ matrices
            calibration[f"K_{role}"] = RAW  # deliberately different, verify precedence
        poses = np.tile(np.eye(4), (5 if wrist else 2, 1, 1))
        poses[:, 0, 3] = cam + np.arange(len(poses))
        calibration[f"T_{role}"] = poses
    info_path.write_text(json.dumps(info))
    np.savez(root / "meta/calibration.npz", **calibration)
    (root / "active_indices.json").write_text(json.dumps({"total_frames": 5, "active_indices": [1, 3, 4]}))
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_openarm_v1_cache.py",
            "--dataset-root",
            root,
            "--out-dir",
            base,
            "--roles",
            *CAMERAS,
            "--rgb",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    for role in CAMERAS:
        directory = base / "pi3x_224" / role
        directory.mkdir(parents=True)
        for j, field in enumerate(("xy", "log_z", "conf")):
            channels = 2 if field == "xy" else 1
            values = np.arange(5)[:, None, None, None] + ROLES.index(role) * 10 + j * 100 + np.arange(channels)
            np.save(directory / f"{field}.npy", np.broadcast_to(values, (5, 224, 224, channels)).astype(np.float16))
    return root, base


def test_rgb_cli_and_partial_cache(prepared, tmp_path, monkeypatch):
    root, base = prepared
    directory = base / "rgb_224"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["total_frames"] == 5
    assert manifest["roles"] == dict.fromkeys(CAMERAS, 5)
    raw = data_loader.LocalLeRobotV3Dataset(root, action_horizon=1, selected_video_keys=KEYS)
    for i in (0, 2, 4):
        row = raw[i]
        for role, key in zip(CAMERAS, KEYS, strict=True):
            cached = np.load(directory / f"{role}.npy", mmap_mode="r")
            np.testing.assert_array_equal(cached[i], image_tools.resize_with_pad(row[key], 224, 224))

    (tmp_path / "wrist_right.npy").symlink_to(directory / "wrist_right.npy")
    decoded = []
    original = av.open

    def record(path):
        decoded.append(path)
        return original(path)

    monkeypatch.setattr(av, "open", record)
    single = data_loader.LocalLeRobotV3Dataset(
        root, action_horizon=1, selected_video_keys=KEYS, agent_camera_keys=(KEYS[0],)
    )
    assert single[2]["agent_cam_name"] == "agent"
    assert len(decoded) == 2
    decoded.clear()
    mixed = data_loader.LocalLeRobotV3Dataset(
        root,
        action_horizon=2,
        selected_video_keys=(KEYS[-1],),
        agent_camera_keys=KEYS[:-1],
        predecoded_video_cache_root=tmp_path,
    )
    row = mixed[3]
    assert len(decoded) == 1
    assert f"images.{row['agent_cam_name']}/" in decoded[0]
    assert row["observation.images.agent_selected"].shape == (480, 640, 3)
    assert row[KEYS[-1]].shape == (224, 224, 3)
    assert row["agent_intrinsic"][1, 2] == 230
    assert row["wrist_intrinsic"][1, 2] == pytest.approx(108.5)


def test_filtered_mmap_alignment(prepared, monkeypatch):
    root, base = prepared
    monkeypatch.setenv("OPENARM_DATASET_DIR", str(root))
    monkeypatch.setenv("OPENARM_RGB_CACHE_DIR", str(base / "rgb_224"))
    monkeypatch.setenv("OPENARM_PI3X_CACHE_DIR", str(base / "pi3x_224"))
    monkeypatch.setenv("OPENARM_ACTIVE_INDICES_PATH", str(root / "active_indices.json"))
    monkeypatch.delenv("OPENARM_TRAIN_AGENT_CAMERAS", raising=False)
    monkeypatch.delenv("OPENARM_CALIBRATION_PATH", raising=False)
    monkeypatch.setattr(av, "open", lambda *_: pytest.fail("MP4 opened on cache hit"))
    train = config.get_config(PREFIX + "g3vla_stage1")
    cfg = train.data.create(train.assets_dirs, train.model)
    dataset = data_loader.create_torch_dataset(cfg, 3, train.model)
    transform = transforms.compose(
        [*cfg.repack_transforms.inputs, *cfg.data_transforms.inputs, transforms.ResizeImages(224, 224)]
    )
    seen = set()
    monkeypatch.setattr(random, "choice", random.Random(17).choice)
    for n in range(15):
        row = dataset[n % 3]
        i = [1, 3, 4][n % 3]
        assert row["index"] == i
        role = row["agent_cam_name"]
        seen.add(role)
        cam = ROLES.index(role)
        assert not set(KEYS[:-1]).intersection(row)
        absolute = row["action"].copy()
        item = transform(row)
        assert tuple(item["image_mask"].values()) == (True, True, False)
        assert not item["image"]["right_wrist_0_rgb"].any()
        assert "right_wrist_intrinsic" not in item
        assert "right_wrist_extrinsic" not in item
        for slot, c, offset, name in [(0, cam, int(i >= 2), "agent"), (1, 1, i, "wrist")]:
            np.testing.assert_array_equal(item["image"][model.IMAGE_KEYS[slot]][112, 112], [10, c, i + c])
            assert item[f"{name}_extrinsic"][0, 3] == c + offset
            expected = RAW.copy()
            expected[0, 0] += c + (offset if slot == 0 else 0)
            np.testing.assert_allclose(item[f"{name}_intrinsic"], PIXEL @ expected)
            for j, field in enumerate(("xy", "logz", "conf")):
                values = item[f"pi3x_target_{field}"]
                channels = 2 if j == 0 else 1
                assert values.shape == (2, 224, 224, channels)
                assert values.dtype == np.float32
                np.testing.assert_array_equal(values[slot, 0, 0], i + c * 10 + j * 100 + np.arange(channels))
        np.testing.assert_array_equal(item["actions"][:, [7, 15]], absolute[:, [7, 15]])
        output = transforms.compose(cfg.data_transforms.outputs)(item)
        np.testing.assert_allclose(output["actions"], absolute, atol=2e-6)
    assert seen == set(CAMERAS[:-1])
    # Parent accesses must never cause spawn to serialize mapped pixels.
    assert len(pickle.dumps((dataset, transform))) < 100_000
    full = data_loader.transform_dataset(dataset, cfg, skip_norm_stats=True)
    loader = data_loader.TorchDataLoader(full, local_batch_size=2, num_batches=1, num_workers=1, framework="pytorch")
    obs, actions = next(iter(data_loader.DataLoaderImpl(cfg, loader)))
    assert obs.pi3x_target_xy.shape == (2, 2, 224, 224, 2)
    assert obs.right_wrist_intrinsic is None
    assert actions.shape == (2, 3, 32)
    torch.testing.assert_close(obs.pi3x_target_xy[:, 1, 0, 0, 0], torch.tensor([11.0, 13.0]))


@pytest.mark.parametrize("resize_numpy", [True, False])
def test_letterbox_once(resize_numpy):
    image = np.zeros((480, 640, 3), np.uint8)
    item = openarm_policy.OpenArmV1Inputs()(
        {
            "observation/base_image": image,
            "observation/wrist_image": image,
            "observation/state": np.arange(16),
            "agent_intrinsic": RAW.copy(),
            "observation/wrist_intrinsic": RAW.copy(),
            "prompt": b"move",
        }
    )
    assert item.pop("prompt") == "move"
    assert "actions" not in item
    if resize_numpy:
        resize = transforms.ResizeImages(224, 224)
        item = resize(resize(item))
    obs = model.Observation.from_dict(
        next(iter(data_loader.TorchDataLoader([item], local_batch_size=1, framework="pytorch")))
    )
    processed = preprocessing_pytorch.preprocess_observation_pytorch(obs)
    for matrix in (processed.agent_intrinsic, processed.wrist_intrinsic):
        torch.testing.assert_close(matrix[0], torch.from_numpy(PIXEL @ RAW))


def test_sampler_epoch():
    dataset = list(range(8))
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True)
    inner = data_loader.TorchDataLoader(dataset, sampler=sampler, local_batch_size=2, framework="pytorch")
    loader = data_loader.DataLoaderImpl(config.DataConfig(), inner)
    loader.set_epoch(7)
    assert len(loader) == 2
    assert sampler.epoch == 7
    iterator = iter(inner)
    assert torch.cat([next(iterator), next(iterator)]).tolist() == list(sampler)
    first = next(iterator)
    assert sampler.epoch == 8
    assert first.tolist() == list(sampler)[:2]


@pytest.mark.parametrize("recipe", ["baseline", "g3vla_stage1", "g3vla_stage2", "noprope_stage1", "noprope_stage2"])
def test_recipes(recipe, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENARM_TRAIN_AGENT_CAMERAS", "agent_5")
    monkeypatch.setenv("OPENARM_ASSETS_DIR", str(tmp_path))
    monkeypatch.setenv("OPENARM_ASSET_ID", "shared")
    stats = normalize.NormStats(mean=np.arange(16), std=np.ones(16), q01=np.zeros(16), q99=np.ones(16))
    normalize.save(tmp_path / "shared", {"state": stats, "actions": stats})
    train = config.get_config(PREFIX + recipe)
    cfg = train.data.create(train.assets_dirs, train.model)
    assert cfg.asset_id == "shared"
    np.testing.assert_array_equal(cfg.norm_stats["actions"].mean, stats.mean)
    assert cfg.use_quantile_norm
    assert cfg.agent_camera_keys == (KEYS[2],)
    assert cfg.idle_filter.enabled
    assert cfg.idle_filter.action_threshold == config.OPENARM_IDLE_THRESHOLDS
    assert train.model.pi05
    assert train.model.discrete_state_input
    assert not train.model.view_enc_type
    first = recipe.endswith("stage1")
    assert train.num_train_steps == train.lr_schedule.decay_steps == (5000 if first else 30000)
    assert train.lr_schedule.warmup_steps == (500 if first else 1000)
    assert (train.lr_schedule.peak_lr, train.lr_schedule.decay_lr) == (2.5e-5, 2.5e-6)
    assert (train.batch_size, train.ema_decay, train.save_interval, train.keep_period) == (8, 0.99, 2500, 5000)
    assert train.trainable_prefixes == (("cross_view_fusion", "ray_embed", "aux_point_head") if first else ())
    assert train.model.action_loss_weight == (0.1 if first else 1.0)
    assert train.model.pose_enc_type == ("prope" if recipe.startswith("g3vla") else "null")
    head = train.model.aux_point_head
    assert train.data.use_pi3x == head.enabled == train.model.ray_enc_type == (recipe != "baseline")
    if head.enabled:
        assert train.model.disable_geometric_augs
        assert train.model.ray_input_mode == "camera"
        assert train.model.cross_view == gemma.CrossViewFusionConfig(
            type="standard", aa_order="fg", prope_layer_idx=(0,)
        )
        assert head.loss_weight == (1.0 if first else 0.05)
        assert (head.output_resolution, head.loss_type, head.legacy_conf_threshold) == (224, "legacy_conf_mse", 0.1)
    else:
        assert train.model.cross_view.type == "none"


def test_teacher_cache(prepared, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    from scripts import prepare_openarm_v1_cache as producer

    root, base = prepared
    (tmp_path / "rgb_224").symlink_to(base / "rgb_224")
    monkeypatch.setattr(producer, "_load_teacher", lambda *_: None)
    seen = []

    def predict(_teacher, images, matrices, *, output_resolution, log_z_mode):
        assert output_resolution == 224
        assert log_z_mode == "raw"
        assert images.shape[1:] == (3, 224, 224)
        torch.testing.assert_close(images[:, 0, 112, 112], torch.full((len(images),), 10 / 255))
        seen.extend(matrices[:, 0, 0].tolist())
        xy = images[:, :2].permute(0, 2, 3, 1)
        return xy, torch.full_like(xy[..., :1], -2), torch.full_like(xy[..., :1], 4)

    monkeypatch.setattr(producer.teacher, "teacher_patch_forward", predict)
    producer.main(
        [
            "--dataset-root",
            str(root),
            "--out-dir",
            str(tmp_path),
            "--roles",
            "agent_3",
            "--pi3x",
            "--device",
            "cpu",
            "--batch-size",
            "3",
            "--calibration-path",
            str(root / "meta/calibration.npz"),
        ]
    )
    np.testing.assert_allclose(seen, np.array([504, 504, 505, 505, 505]) * 0.35)
    directory = tmp_path / "pi3x_224/agent_3"
    conf = np.load(directory / "conf.npy", mmap_mode="r")
    assert conf.dtype == np.float16
    assert conf.shape == (5, 224, 224, 1)
    assert np.all(conf[:, :28] == -20)
    assert np.all(conf[:, -28:] == -20)
    assert np.all(conf[:, 28:-28] == 4)
    assert np.all(np.load(directory / "log_z.npy", mmap_mode="r") == -2)


class _SmallVision(gemma.PaliGemmaWithExpertModel):
    """Use the actual patched SigLIP, ray embedding and fusion without the billion-parameter language model."""

    def __init__(self, tower):
        nn.Module.__init__(self)
        self.paligemma = nn.Module()
        self.paligemma.model = nn.Module()
        self.paligemma.model.vision_tower = tower
        self.paligemma.model.multi_modal_projector = nn.Identity()
        attention = SimpleNamespace(q_proj=nn.Linear(32, 32))
        self.paligemma.language_model = SimpleNamespace(
            embed_tokens=nn.Embedding(2, 32), layers=[SimpleNamespace(self_attn=attention)]
        )
        self.view_enc_type = False
        self.pose_enc_type = "prope"
        self.ray_enc_type = True
        self.ray_input_mode = "camera"
        self.ray_embed = gemma.PatchEmbed(in_chans=2, embed_dim=32)
        self.position_getter = gemma.PositionGetter()
        self.cross_view_config = config.get_config(PREFIX + "g3vla_stage1").model.cross_view
        self.cross_view_fusion = gemma.CrossViewFusion(embed_dim=32, num_heads=2, prope_layer_idx=(0,))
        # Also exercise the softmax kernel which would produce NaNs on all-blocked rows.
        self.cross_view_fusion.frame_blocks[0].attn.fused_attn = False

    def forward(self, inputs_embeds, **kwargs):
        # Stand in for the language/action transformer while retaining the actual
        # PI0 forward, mask generation, auxiliary loss and checkpointed backward.
        prefix, suffix = inputs_embeds
        return (None, suffix + prefix[:, :512].mean(dim=1, keepdim=True)), None


def test_flagship_two_view_gradients(monkeypatch):
    # Import the checked-in replacement in the Transformers package context without editing site-packages.
    path = PROJECT_ROOT / "src/openpi/models_pytorch/transformers_replace/models/siglip/modeling_siglip.py"
    spec = importlib.util.spec_from_file_location("transformers.models.siglip.openpi_siglip", path)
    siglip = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, siglip)
    spec.loader.exec_module(siglip)
    tower = siglip.SiglipVisionModel(
        siglip.SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            image_size=224,
            patch_size=14,
            num_attention_heads=2,
            num_hidden_layers=1,
            vision_use_head=False,
        )
    )
    vision = _SmallVision(tower)
    policy = pi0_pytorch.PI0Pytorch.__new__(pi0_pytorch.PI0Pytorch)
    nn.Module.__init__(policy)
    policy.pose_enc_type = "prope"
    policy.gradient_checkpointing_enabled = True
    policy.paligemma_with_expert = vision
    policy.aux_point_head = PointHead(in_dim=32, hidden_dim=32, num_heads=2, depth=1, output_resolution=224)
    images = torch.randn(1, 3, 3, 224, 224, requires_grad=True)
    masks = torch.tensor([[True, True, False]])
    obs = SimpleNamespace(
        images=dict.fromkeys(model.IMAGE_KEYS),
        agent_intrinsic=torch.from_numpy(PIXEL @ RAW)[None],
        wrist_intrinsic=torch.from_numpy(PIXEL @ RAW)[None],
        agent_extrinsic=torch.eye(4)[None],
        wrist_extrinsic=torch.eye(4)[None],
        right_wrist_intrinsic=None,
        right_wrist_extrinsic=None,
    )
    obs.wrist_extrinsic[0, 0, 3] = 0.3
    lang = torch.zeros(1, 2, dtype=torch.long)

    def run(x, valid, observation):
        return policy.embed_prefix(x, valid, lang, lang.bool(), observation)

    prefix, valid, _, fused = run(images, masks, obs)
    assert valid[:, :512].all()
    assert not valid[:, 512:].any()
    assert torch.isfinite(prefix).all()
    assert not fused[:, 2].any()
    with torch.no_grad():
        two = SimpleNamespace(**vars(obs))
        two.images = dict.fromkeys(model.IMAGE_KEYS[:2])
        reference = run(images[:, :2], masks[:, :2], two)[3]
        torch.testing.assert_close(fused[:, :2], reference, atol=2e-5, rtol=2e-5)
        poisoned = SimpleNamespace(**vars(obs))
        poisoned.right_wrist_intrinsic = torch.zeros(1, 3, 3)
        poisoned.right_wrist_extrinsic = torch.full((1, 4, 4), torch.nan)
        changed = images.detach().clone()
        changed[:, 2] = torch.nan
        torch.testing.assert_close(run(changed, masks, poisoned)[3], fused)

    policy.config = dataclasses.replace(config.get_config(PREFIX + "g3vla_stage1").model, action_horizon=2)
    policy.pi05 = True
    policy.action_in_proj = nn.Linear(32, 32)
    policy.action_out_proj = nn.Linear(32, 32)
    policy.time_mlp_in = nn.Linear(32, 32)
    policy.time_mlp_out = nn.Linear(32, 32)
    confidence = torch.ones(1, 2, 224, 224, 1)
    target = torch.ones_like(confidence)
    confidence[:, :, :28] = -20
    target[:, :, :28] = 100
    observation = model.Observation(
        images=dict(zip(model.IMAGE_KEYS, images.unbind(1), strict=True)),
        image_masks=dict(zip(model.IMAGE_KEYS, masks.unbind(1), strict=True)),
        state=torch.zeros(1, 32),
        tokenized_prompt=lang,
        tokenized_prompt_mask=lang.bool(),
        pi3x_target_xy=target.expand(-1, -1, -1, -1, 2),
        pi3x_target_logz=target,
        pi3x_target_conf=confidence,
        agent_intrinsic=obs.agent_intrinsic,
        wrist_intrinsic=obs.wrist_intrinsic,
        agent_extrinsic=obs.agent_extrinsic,
        wrist_extrinsic=obs.wrist_extrinsic,
    )
    shapes = []
    policy.aux_point_head.register_forward_hook(lambda _, inputs, outputs: shapes.append(outputs[0].shape))
    loss = policy(observation, torch.ones(1, 2, 32)).mean()
    assert shapes == [(1, 2, 224**2, 2)]
    assert policy.last_loss_breakdown["aux_loss"] == pytest.approx(2)
    assert torch.isfinite(loss)
    loss.backward()
    assert not images.grad[:, 2].any()
    assert images.grad[:, :2].abs().sum() > 0
    for module in (vision.ray_embed, vision.cross_view_fusion, policy.aux_point_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert vision.ray_embed.proj.weight.grad.abs().sum() > 0
    assert vision.cross_view_fusion.pose_inject_blocks[0].attn.qkv.weight.grad.abs().sum() > 0
