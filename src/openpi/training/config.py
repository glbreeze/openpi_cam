"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import os
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.cross_view_config as cross_view_config
import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.point_head_config as point_head_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.openarm_policy as openarm_policy
import openpi.policies.real_robot_policy as real_robot_policy
import openpi.policies.robocasa_policy as robocasa_policy
import openpi.policies.robotwin_policy as robotwin_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
from openpi.training.idle_filter import IdleFilterConfig
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter

HF_NAME = "glbreeze"


def _get_local_geo_root() -> pathlib.Path:
    env_root = os.environ.get("OPENPI_GEO_ROOT")
    if env_root:
        return pathlib.Path(env_root).expanduser().resolve()
    return pathlib.Path(__file__).resolve().parents[4]


LOCAL_GEO_ROOT = _get_local_geo_root()
LOCAL_OPENPI_CACHE = LOCAL_GEO_ROOT / ".cache" / "openpi"


def _get_pi3x_targets_root(dataset_name: str, *, resolution: int | None = None) -> str:
    if resolution is None:
        override_env = "OPENPI_PI3X_TARGETS_BASE_DIR"
        default_subdir = "pi3x_targets"
    else:
        override_env = f"OPENPI_PI3X_TARGETS_{resolution}_BASE_DIR"
        default_subdir = f"pi3x_targets_{resolution}"

    base_dir = os.environ.get(override_env)
    if base_dir:
        return str(pathlib.Path(base_dir).expanduser().resolve() / dataset_name)
    return str((LOCAL_OPENPI_CACHE / default_subdir / dataset_name).resolve())


ROBOCASA24_BUNDLE = pathlib.Path(
    os.environ.get("ROBOCASA24_BUNDLE", "/scratch/yz11445/robocasa-human50")
).expanduser()
ROBOCASA24_LEROBOT_ROOT = pathlib.Path(
    os.environ.get("ROBOCASA24_LEROBOT_ROOT", "/scratch/yz11445/robocasa24/all24_human_camaware")
).expanduser()
ROBOCASA24_ASSETS_DIR = pathlib.Path(
    os.environ.get("ROBOCASA24_ASSETS_DIR", "/scratch/yz11445/pi0_robocasa24")
).expanduser()
ROBOCASA24_PI3X_TARGETS_ROOT = pathlib.Path(
    os.environ.get(
        "ROBOCASA24_PI3X_TARGETS_ROOT",
        "/scratch/yz11445/pi3x_targets_224/robocasa24_all24_human_camaware",
    )
).expanduser()
ROBOCASA24_GT_TARGETS_ROOT = pathlib.Path(
    os.environ.get(
        "ROBOCASA24_GT_TARGETS_ROOT",
        "/scratch/yz11445/.cache/openpi/gt_point_targets_grid224_camfix/robocasa24_all24_human_camaware",
    )
).expanduser()


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Optional local root for a LeRobot dataset. When set, the loader reads the
    # dataset directly from disk instead of from `HF_LEROBOT_HOME / repo_id`.
    local_dataset_root: str | None = None
    # Optional LeRobot video decoder backend override. Useful when the default
    # `torchcodec` backend is unavailable in the runtime environment.
    video_backend: str | None = None
    # Optional subset of LeRobot video keys to decode per sample. This keeps
    # real-robot training from decoding camera streams that the config does not use.
    selected_video_keys: Sequence[str] = ()
    # Local v3 multi-camera sampling and OpenCV camera-to-base calibration.
    agent_camera_keys: tuple[str, ...] = ()
    wrist_camera_key: str = "observation.images.wrist_right"
    calibration_path: str | None = None
    # Optional root for a predecoded array-backed video cache. When present, the
    # local LeRobot loader reads `.npy` frames instead of seeking source mp4s.
    predecoded_video_cache_root: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Optional subset of LeRobot task indices to include during training.
    task_indices: Sequence[int] = ()

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()
    # Select LeRobot start rows before transforms, for both training and normalization.
    idle_filter: IdleFilterConfig = dataclasses.field(default_factory=IdleFilterConfig)


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobotwinDataConfig(DataConfigFactory):
    # If true, convert joint dimensions to deltas while keeping grippers absolute.
    use_delta_joint_actions: bool = True
    # If provided, inject this prompt when dataset/inference inputs do not already contain one.
    default_prompt: str | None = None
    # If true, map the Aloha-style joint/gripper conventions into the pi pretraining convention.
    adapt_to_pi: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[robotwin_policy.RobotwinInputs(model_type=model_config.model_type, adapt_to_pi=self.adapt_to_pi)],
            outputs=[robotwin_policy.RobotwinOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobotwinCamDataConfig(DataConfigFactory):
    """Cam-aware RoboTwin2.0 LeRobot v2.1 config: 3 cams + per-cam K + per-cam T_wc.

    Mirrors `LeRobotLiberoDataConfig` — same Pi3X / GT-mix point-target plumbing,
    same `include_cam_extrinsics` switch — but maps RoboTwin's three cameras
    (cam_high, cam_left_wrist, cam_right_wrist) into the model's agent / wrist /
    right_wrist slots via `RobotwinCamInputs`.

    Repack maps the converter's output schema:
        observation.images.<cam>     -> observation/<cam>
        observation.<cam>_extrinsic  -> observation/<cam>_extrinsic   (4,4 OpenCV T_wc)
        observation.<cam>_intrinsic  -> observation/<cam>_intrinsic   (3,3)
    """

    use_delta_joint_actions: bool = True
    default_prompt: str | None = None
    # IMPORTANT: default False for RoboTwin. The `adapt_to_pi` path applies
    # Trossen-Aloha-specific kinematics (joint flip mask and a gripper
    # linear->angular transform with Trossen linkage constants
    # arm_length=0.036, horn_radius=0.022, range [0.01844, 0.0580]).
    # RoboTwin's aloha-agilex uses arx5 arms with gripper_scale=[-0.01, 0.045],
    # so the Trossen transform collapses both open and closed gripper positions
    # to ~-1 in pi0 angular space, destroying the gripper signal. Setting this
    # True yielded 0% success on handover_block. Leave False unless you know
    # the data is from real Trossen hardware.
    adapt_to_pi: bool = False
    include_cam_extrinsics: bool = False
    pi3x_targets_root: str | None = None
    gt_point_targets_root: str | None = None
    point_target_gt_ratio: float = 0.5
    point_target_mix_seed: int = 0
    point_target_mix_mode: Literal["sample", "dual_loss"] = "sample"
    # Mirrors LeRobotLiberoDataConfig.pi3x_cache_legacy_flip. Default False
    # because the RoboTwin caches in this repo were built with the fixed
    # cache_pi3x_targets._prep_images orientation. Set True only if you
    # somehow re-cache against an old/legacy script.
    pi3x_cache_legacy_flip: bool = False
    # Cam → cache-subdir mapping for the point-target loaders. The left tuple
    # entry is the model-side cam key (matches `embed_image`'s cam_keys, i.e.
    # `name.split("_0_rgb")[0]`); the right entry is the on-disk subdirectory
    # name under {pi3x,gt_point}_targets_224/<repo_id>/. RoboTwin has three
    # real cameras (head + L/R wrist), so we supervise all three by default
    # — distinct from LIBERO where right_wrist_0_rgb is a zero-padded null
    # cam and is correctly excluded from the loader. The cache must contain
    # subdirs matching this list (build with `cache_pi3x_targets.py --cam-spec
    # agent:cam_high:cam_high_intrinsic,wrist:cam_left_wrist:cam_left_wrist_intrinsic,
    # right_wrist:cam_right_wrist:cam_right_wrist_intrinsic`).
    point_target_cams: tuple[tuple[str, str], ...] = (
        ("base", "agent"),
        ("left_wrist", "wrist"),
        ("right_wrist", "right_wrist"),
    )
    # Model-side cam keys (left entry of `point_target_cams`) for which the Pi3X
    # teacher is silenced — see `DualPointTargetLoader.pi3x_disabled_cams`. Used
    # for RoboTwin's `right_wrist` where the gripper occludes the frame and Pi3X
    # collapses to a depth prior. Only applies when both pi3x_targets_root and
    # gt_point_targets_root are set with `point_target_mix_mode="dual_loss"`.
    pi3x_disabled_cams: tuple[str, ...] = ()

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # Repack passes the LeRobot-native dot-form keys straight through so the
        # downstream RobotwinCamInputs / RobotwinInputs sees its expected keys.
        # The repack is still required because we have to whitelist exactly what
        # to keep AND inject point-target arrays via the loaders below.
        repack_structure = {
            "observation.images.cam_high": "observation.images.cam_high",
            "observation.images.cam_left_wrist": "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist": "observation.images.cam_right_wrist",
            "observation.state": "observation.state",
            "action": "action",
            "task": "task",
        }
        if self.include_cam_extrinsics:
            for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                repack_structure[f"observation.{cam}_extrinsic"] = f"observation.{cam}_extrinsic"
                repack_structure[f"observation.{cam}_intrinsic"] = f"observation.{cam}_intrinsic"
        if self.pi3x_targets_root is not None or self.gt_point_targets_root is not None:
            repack_structure["episode_index"] = "episode_index"
            repack_structure["frame_index"] = "frame_index"

        repack_inputs = [_transforms.RepackTransform(repack_structure)]
        if self.pi3x_targets_root is not None and self.gt_point_targets_root is not None:
            if self.point_target_mix_mode == "sample":
                repack_inputs.append(
                    libero_policy.MixedPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_ratio=self.point_target_gt_ratio,
                        seed=self.point_target_mix_seed,
                        cam_to_npz_subdir=self.point_target_cams,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                    )
                )
            elif self.point_target_mix_mode == "dual_loss":
                repack_inputs.append(
                    libero_policy.DualPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_weight=self.point_target_gt_ratio,
                        cam_to_npz_subdir=self.point_target_cams,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                        pi3x_disabled_cams=self.pi3x_disabled_cams,
                    )
                )
            else:
                raise ValueError(f"Unsupported point_target_mix_mode={self.point_target_mix_mode!r}")
        elif self.pi3x_targets_root is not None:
            repack_inputs.append(
                libero_policy.Pi3xLiberoTargetLoader(
                    root=self.pi3x_targets_root,
                    cam_to_npz_subdir=self.point_target_cams,
                    pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                )
            )
        elif self.gt_point_targets_root is not None:
            repack_inputs.append(
                libero_policy.MixedPointTargetLoader(
                    pi3x_root=self.gt_point_targets_root,
                    gt_root=self.gt_point_targets_root,
                    gt_ratio=1.0,
                    seed=self.point_target_mix_seed,
                    cam_to_npz_subdir=self.point_target_cams,
                )
            )
        repack_transform = _transforms.Group(inputs=repack_inputs)

        data_transforms = _transforms.Group(
            inputs=[
                robotwin_policy.RobotwinCamInputs(model_type=model_config.model_type, adapt_to_pi=self.adapt_to_pi)
            ],
            outputs=[robotwin_policy.RobotwinOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobocasaCamDataConfig(DataConfigFactory):
    """Cam-aware RoboCasa LeRobot v2.1 config: 2-3 cams + per-cam K + T_wc.

    Mirrors `LeRobotRobotwinCamDataConfig` — same Pi3X / GT-mix point-target
    plumbing, same `include_cam_extrinsics` switch — but maps RoboCasa cameras
    into the model's agent / wrist / right_wrist slots via `RobocasaCamInputs`.
    RoboCasa365 uses all three cameras; RoboCasa v0 human50 uses two cameras
    and pads right_wrist when `include_right_agentview=False`.

    Repack maps the upstream LeRobot converter's keys:
        observation.images.robot0_<cam>        -> observation/<cam>
        observation.<cam>_extrinsic            -> observation/<cam>_extrinsic   (4,4 T_wc)
        observation.<cam>_intrinsic            -> observation/<cam>_intrinsic   (3,3 natural OpenGL K)

    where <cam> ∈ {agentview_left, agentview_right, eye_in_hand}. Set
    `extrinsics_are_opencv=True` for LeRobot exports that already store
    OpenCV-frame camera-to-world matrices; leave it false for raw MuJoCo /
    OpenGL matrices. Existing RoboCasa24 checkpoints in this workspace were
    trained with the legacy false setting.
    """

    # RoboCasa actions in the LeRobot row are absolute (eef_pos / eef_rot
    # targets, not deltas), so a delta transform on the arm dims is the
    # standard Pi0 path. Same flag name as LeRobotRobotwinCamDataConfig but
    # the mask is different (single-arm + base + control_mode layout).
    use_delta_joint_actions: bool = False
    default_prompt: str | None = None
    include_cam_extrinsics: bool = False
    extrinsics_are_opencv: bool = False
    include_right_agentview: bool = True
    pi3x_targets_root: str | None = None
    gt_point_targets_root: str | None = None
    point_target_gt_ratio: float = 0.5
    point_target_mix_seed: int = 0
    point_target_mix_mode: Literal["sample", "dual_loss"] = "sample"
    pi3x_cache_legacy_flip: bool = False
    # Cam → cache-subdir mapping for point-target loaders. Left entry is the
    # model-side cam key (matches `embed_image`'s cam_keys, i.e.
    # `name.split("_0_rgb")[0]`); right entry is the on-disk subdir name
    # under {pi3x,gt_point}_targets_224/<repo_id>/.
    point_target_cams: tuple[tuple[str, str], ...] = (
        ("base", "agent"),
        ("left_wrist", "wrist"),
        ("right_wrist", "right_wrist"),
    )
    pi3x_disabled_cams: tuple[str, ...] = ()

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_structure = {
            "observation.images.robot0_agentview_left": "observation.images.robot0_agentview_left",
            "observation.images.robot0_eye_in_hand": "observation.images.robot0_eye_in_hand",
            "observation.state": "observation.state",
            "action": "action",
            "task": "task",
        }
        if self.include_right_agentview:
            repack_structure["observation.images.robot0_agentview_right"] = (
                "observation.images.robot0_agentview_right"
            )
        if self.include_cam_extrinsics:
            cams = ["agentview_left", "eye_in_hand"]
            if self.include_right_agentview:
                cams.append("agentview_right")
            for cam in cams:
                repack_structure[f"observation.{cam}_extrinsic"] = f"observation.{cam}_extrinsic"
                repack_structure[f"observation.{cam}_intrinsic"] = f"observation.{cam}_intrinsic"
        if self.pi3x_targets_root is not None or self.gt_point_targets_root is not None:
            repack_structure["episode_index"] = "episode_index"
            repack_structure["frame_index"] = "frame_index"

        repack_inputs = [_transforms.RepackTransform(repack_structure)]
        if self.pi3x_targets_root is not None and self.gt_point_targets_root is not None:
            if self.point_target_mix_mode == "sample":
                repack_inputs.append(
                    libero_policy.MixedPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_ratio=self.point_target_gt_ratio,
                        seed=self.point_target_mix_seed,
                        cam_to_npz_subdir=self.point_target_cams,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                    )
                )
            elif self.point_target_mix_mode == "dual_loss":
                repack_inputs.append(
                    libero_policy.DualPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_weight=self.point_target_gt_ratio,
                        cam_to_npz_subdir=self.point_target_cams,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                        pi3x_disabled_cams=self.pi3x_disabled_cams,
                    )
                )
            else:
                raise ValueError(f"Unsupported point_target_mix_mode={self.point_target_mix_mode!r}")
        elif self.pi3x_targets_root is not None:
            repack_inputs.append(
                libero_policy.Pi3xLiberoTargetLoader(
                    root=self.pi3x_targets_root,
                    cam_to_npz_subdir=self.point_target_cams,
                    pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                )
            )
        elif self.gt_point_targets_root is not None:
            repack_inputs.append(
                libero_policy.MixedPointTargetLoader(
                    pi3x_root=self.gt_point_targets_root,
                    gt_root=self.gt_point_targets_root,
                    gt_ratio=1.0,
                    seed=self.point_target_mix_seed,
                    cam_to_npz_subdir=self.point_target_cams,
                )
            )
        repack_transform = _transforms.Group(inputs=repack_inputs)

        data_transforms = _transforms.Group(
            inputs=[
                robocasa_policy.RobocasaCamInputs(
                    model_type=model_config.model_type,
                    extrinsics_are_opencv=self.extrinsics_are_opencv,
                )
            ],
            outputs=[robocasa_policy.RobocasaOutputs()],
        )
        if self.use_delta_joint_actions:
            # Action layout (12-d): [base_motion(4), control_mode(1), eef_pos(3),
            # eef_rot(3), gripper(1)]. We only delta-ify eef_pos+eef_rot (dims
            # 5..10); base_motion + control_mode + gripper stay absolute.
            delta_action_mask = _transforms.make_bool_mask(-5, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False
    include_cam_extrinsics: bool = False
    # When set, attach a Pi3xLiberoTargetLoader after the repack so the auxiliary
    # point head can be supervised with cached patch-resolution Pi3X targets at
    # `{root}/{cam}/episode_NNNNNN.npz`.
    pi3x_targets_root: str | None = None
    # Optional simulator-GT point target cache. When set together with
    # `pi3x_targets_root`, use either a deterministic per-sample mix of GT and Pi3X
    # (`point_target_mix_mode="sample"`) or the best-practice dual loss
    # alpha * L(pred, GT) + (1-alpha) * L(pred, Pi3X)
    # (`point_target_mix_mode="dual_loss"`).
    gt_point_targets_root: str | None = None
    point_target_gt_ratio: float = 0.5
    point_target_mix_seed: int = 0
    point_target_mix_mode: Literal["sample", "dual_loss"] = "sample"
    # Set to True when consuming a Pi3X cache produced before the
    # `cache_pi3x_targets._prep_images` orientation fix. Applies a 180-degree
    # spatial flip to Pi3X-loaded views (only) at load time so they line up with
    # the parquet-orientation image the model trains on. Leave False for caches
    # generated with the fixed script.
    pi3x_cache_legacy_flip: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.

        repack_structure = {
            "observation/image": "image",
            "observation/wrist_image": "wrist_image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
        if self.include_cam_extrinsics:
            repack_structure.update(
                {
                    "observation/agent_extrinsic": "agent_extrinsic",
                    "observation/wrist_extrinsic": "wrist_extrinsic",
                    "observation/agent_intrinsic": "agent_intrinsic",
                    "observation/wrist_intrinsic": "wrist_intrinsic",
                }
            )
        if self.pi3x_targets_root is not None or self.gt_point_targets_root is not None:
            # Carry LeRobot row indices through the repack so Pi3xLiberoTargetLoader
            # can look up cached teacher targets per (episode, frame).
            repack_structure["episode_index"] = "episode_index"
            repack_structure["frame_index"] = "frame_index"

        repack_inputs = [_transforms.RepackTransform(repack_structure)]
        if self.pi3x_targets_root is not None and self.gt_point_targets_root is not None:
            if self.point_target_mix_mode == "sample":
                repack_inputs.append(
                    libero_policy.MixedPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_ratio=self.point_target_gt_ratio,
                        seed=self.point_target_mix_seed,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                    )
                )
            elif self.point_target_mix_mode == "dual_loss":
                repack_inputs.append(
                    libero_policy.DualPointTargetLoader(
                        pi3x_root=self.pi3x_targets_root,
                        gt_root=self.gt_point_targets_root,
                        gt_weight=self.point_target_gt_ratio,
                        pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                    )
                )
            else:
                raise ValueError(f"Unsupported point_target_mix_mode={self.point_target_mix_mode!r}")
        elif self.pi3x_targets_root is not None:
            repack_inputs.append(
                libero_policy.Pi3xLiberoTargetLoader(
                    root=self.pi3x_targets_root,
                    pi3x_legacy_flip=self.pi3x_cache_legacy_flip,
                )
            )
        elif self.gt_point_targets_root is not None:
            repack_inputs.append(
                libero_policy.MixedPointTargetLoader(
                    pi3x_root=self.gt_point_targets_root,
                    gt_root=self.gt_point_targets_root,
                    gt_ratio=1.0,
                    seed=self.point_target_mix_seed,
                )
            )
        repack_transform = _transforms.Group(inputs=repack_inputs)

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


OPENARM_IDLE_THRESHOLDS = ((0.5,) * 7 + (1.0,)) * 2


@dataclasses.dataclass(frozen=True)
class LeRobotOpenArmDataConfig(DataConfigFactory):
    """Select three of the seven Thor streams. Pi3X subdirectories use the selected camera roles."""

    repo_id: str = "openarm"
    local_dataset_root: str | None = None
    base_camera_key: str = "observation.images.agent_5"
    left_wrist_camera_key: str = "observation.images.wrist_left"
    right_wrist_camera_key: str = "observation.images.wrist_right"
    use_delta_joint_actions: bool = True
    pi3x_targets_root: str | None = None
    idle_filter: IdleFilterConfig = dataclasses.field(
        default_factory=lambda: IdleFilterConfig(
            enabled=True, window_steps=15, action_threshold=OPENARM_IDLE_THRESHOLDS
        )
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        cameras = (self.base_camera_key, self.left_wrist_camera_key, self.right_wrist_camera_key)
        structure = {
            "observation/base_image": self.base_camera_key,
            "observation/left_wrist_image": self.left_wrist_camera_key,
            "observation/right_wrist_image": self.right_wrist_camera_key,
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
        repack_inputs: list[_transforms.DataTransformFn] = []
        if self.pi3x_targets_root is not None:
            structure.update(episode_index="episode_index", frame_index="frame_index")
            repack_inputs.append(
                libero_policy.Pi3xLiberoTargetLoader(
                    root=self.pi3x_targets_root,
                    cam_to_npz_subdir=tuple(
                        (slot, key.removeprefix("observation.images."))
                        for slot, key in zip(("base", "left_wrist", "right_wrist"), cameras, strict=True)
                    ),
                )
            )
        data_transforms = _transforms.Group(
            inputs=[openarm_policy.OpenArmInputs(model_type=model_config.model_type)],
            outputs=[openarm_policy.OpenArmOutputs()],
        )
        if self.use_delta_joint_actions:
            mask = _transforms.make_bool_mask(7, -1, 7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(mask)],
                outputs=[_transforms.AbsoluteActions(mask)],
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            local_dataset_root=self.local_dataset_root or os.getenv("OPENARM_DATASET_DIR") or os.getenv("DATASET_DIR"),
            video_backend="pyav",
            selected_video_keys=cameras,
            prompt_from_task=True,
            action_sequence_keys=("action",),
            idle_filter=self.idle_filter,
            repack_transforms=_transforms.Group(inputs=[_transforms.RepackTransform(structure), *repack_inputs]),
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotOpenArmV1DataConfig(DataConfigFactory):
    """Sample one AgentView and pair it with the physical right wrist."""

    repo_id: str = "openarm"
    train_agent_cameras: tuple[str, ...] = (
        "observation.images.agent",
        "observation.images.agent_3",
        "observation.images.agent_5",
    )
    wrist_camera_key: str = "observation.images.wrist_right"
    local_dataset_root: str | None = None
    predecoded_video_cache_root: str | None = None
    calibration_path: str | None = None
    active_indices_path: str | None = None
    use_delta_joint_actions: bool = True
    use_pi3x: bool = False
    pi3x_targets_root: str | None = None

    def shared_assets(self, assets_dirs: pathlib.Path) -> AssetsConfig:
        return AssetsConfig(
            assets_dir=self.assets.assets_dir
            or os.getenv("OPENARM_ASSETS_DIR")
            or str(assets_dirs.parent / "pi05_openarm_v1_baseline"),
            asset_id=self.assets.asset_id or os.getenv("OPENARM_ASSET_ID") or self.repo_id,
        )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        agents = self.train_agent_cameras
        if override_keys := os.getenv("OPENARM_TRAIN_AGENT_CAMERAS"):
            agents = tuple(
                "observation.images." + role.removeprefix("observation.images.")
                for role in override_keys.replace(",", " ").split()
            )
        if not agents:
            raise ValueError("OpenArm v1 requires at least one AgentView")
        root = self.local_dataset_root or os.getenv("OPENARM_DATASET_DIR") or os.getenv("DATASET_DIR")
        calibration = self.calibration_path or os.getenv("OPENARM_CALIBRATION_PATH")
        # Cached Pi3X labels need no camera inputs. Calibrated rays do, even with null pose encoding.
        needs_geometry = isinstance(model_config, pi0_config.Pi0Config) and (
            model_config.pose_enc_type != "null"
            or (model_config.ray_enc_type and model_config.ray_input_mode != "fixed_2d")
        )
        if root and not calibration:
            default = pathlib.Path(root).expanduser() / "meta/calibration.npz"
            if needs_geometry or default.is_file():
                calibration = str(default)
        repack: list[_transforms.DataTransformFn] = [openarm_policy.OpenArmV1Repack(self.wrist_camera_key)]
        if self.use_pi3x:
            repack.append(
                openarm_policy.OpenArmPi3xMmapTargetLoader(
                    root=self.pi3x_targets_root or os.getenv("OPENARM_PI3X_CACHE_DIR"),
                    wrist_role=self.wrist_camera_key.split(".")[-1],
                )
            )
        transforms = _transforms.Group(
            inputs=[
                openarm_policy.OpenArmV1Inputs(model_type=model_config.model_type, require_geometry=needs_geometry)
            ],
            outputs=[openarm_policy.OpenArmV1Outputs()],
        )
        if self.use_delta_joint_actions:
            mask = _transforms.make_bool_mask(7, -1, 7, -1)
            transforms = transforms.push(
                inputs=[_transforms.DeltaActions(mask)], outputs=[_transforms.AbsoluteActions(mask)]
            )
        factory = dataclasses.replace(self, assets=self.shared_assets(assets_dirs))
        return dataclasses.replace(
            factory.create_base_config(assets_dirs, model_config),
            local_dataset_root=root,
            selected_video_keys=(*agents, self.wrist_camera_key),
            agent_camera_keys=agents,
            wrist_camera_key=self.wrist_camera_key,
            video_backend="pyav",
            predecoded_video_cache_root=self.predecoded_video_cache_root or os.getenv("OPENARM_RGB_CACHE_DIR"),
            calibration_path=calibration,
            prompt_from_task=True,
            action_sequence_keys=("action",),
            idle_filter=IdleFilterConfig(
                enabled=True,
                window_steps=15,
                action_threshold=OPENARM_IDLE_THRESHOLDS,
                precomputed_indices_path=self.active_indices_path or os.getenv("OPENARM_ACTIVE_INDICES_PATH"),
            ),
            repack_transforms=_transforms.Group(inputs=repack),
            data_transforms=transforms,
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRealRobotUR5DataConfig(DataConfigFactory):
    # Absolute UR5 joint targets should be converted to deltas while keeping the
    # gripper absolute.
    use_delta_joint_actions: bool = True
    # If provided, inject this prompt when dataset/inference inputs do not
    # already contain one.
    default_prompt: str | None = None
    # Local on-disk root of the LeRobot-format dataset.
    local_dataset_root: str = os.environ.get(
        "DATASET_DIR",
        f"/scratch/{os.environ.get('USER', 'yp2841')}/real_robot_data/ur5_lab_test_tube_camera_shifts",
    )
    # Real-robot videos default to pyav on Torch because torchcodec depends on
    # system FFmpeg shared libraries that are often unavailable on the cluster.
    video_backend: str = os.environ.get("LEROBOT_VIDEO_BACKEND", "pyav")
    # Which third-person camera stream to use as the baseline "base" image.
    base_camera_key: str = "observation.images.context_left_rgb"
    # Which wrist camera stream to use as the baseline wrist image.
    wrist_camera_key: str = "observation.images.wrist_right_rgb"
    # Optional cached GT/Pi3X-style point targets keyed by episode/frame.
    pi3x_targets_root: str | None = None
    # Optional predecoded array cache. Defaults to an env var so baseline logic
    # is unchanged unless the cache path is explicitly provided.
    predecoded_video_cache_root: str | None = dataclasses.field(
        default_factory=lambda: os.environ.get("OPENPI_UR5_PREDECODED_CACHE_DIR")
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_structure = {
            "observation/base_image": self.base_camera_key,
            "observation/wrist_image": self.wrist_camera_key,
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
        if self.pi3x_targets_root is not None:
            repack_structure["episode_index"] = "episode_index"
            repack_structure["frame_index"] = "frame_index"

        repack_inputs = [_transforms.RepackTransform(repack_structure)]
        if self.pi3x_targets_root is not None:
            repack_inputs.append(
                libero_policy.Pi3xLiberoTargetLoader(
                    root=self.pi3x_targets_root,
                    cam_to_npz_subdir=(
                        ("base", "agent"),
                        ("left_wrist", "right_wrist"),
                    ),
                )
            )
        repack_transform = _transforms.Group(inputs=repack_inputs)

        data_transforms = _transforms.Group(
            inputs=[real_robot_policy.RealRobotUR5Inputs(model_type=model_config.model_type)],
            outputs=[real_robot_policy.RealRobotUR5Outputs()],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            local_dataset_root=self.local_dataset_root,
            video_backend=self.video_backend,
            selected_video_keys=(
                self.base_camera_key,
                self.wrist_camera_key,
            ),
            predecoded_video_cache_root=(
                str(pathlib.Path(self.predecoded_video_cache_root).expanduser().resolve())
                if self.predecoded_video_cache_root
                else None
            ),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # PyTorch-only: substring prefixes of parameter names that should remain
    # trainable; everything else is frozen via `requires_grad_(False)`. Used to
    # implement the Stage 1 freeze-backbone curriculum without an env var.
    # The `OPENPI_TRAINABLE_PREFIXES` env var still overrides this when set.
    trainable_prefixes: tuple[str, ...] = ()

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


def _openarm_v1(
    recipe: Literal["baseline", "g3vla", "noprope", "spatial_forcing", "plucker_ray"], stage: int | None = None
) -> TrainConfig:
    fusion = recipe in ("g3vla", "noprope")
    distill = fusion or recipe == "spatial_forcing"
    stage_one = stage == 1
    steps = 5_000 if stage_one else 30_000
    weights = os.getenv("OPENPI_PI05_BASE_DIR") or str(LOCAL_GEO_ROOT / "pi05_base")
    if stage == 2:
        weights = os.getenv("OPENARM_STAGE1_WEIGHT_PATH") or weights
    model = pi0_config.Pi0Config(pi05=True, discrete_state_input=True)
    if distill:
        model = dataclasses.replace(
            model,
            pose_enc_type="prope" if recipe == "g3vla" else "null",
            ray_enc_type=fusion,
            ray_input_mode="camera",
            # Crop/rotation would misalign the pixel-wise teacher targets.
            disable_geometric_augs=True,
            cross_view=(
                cross_view_config.CrossViewFusionConfig(type="standard", aa_order="fg", prope_layer_idx=(0,))
                if fusion
                else cross_view_config.CrossViewFusionConfig(type="none")
            ),
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                output_resolution=224,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                loss_weight=1.0 if stage_one else 0.05,
            ),
            action_loss_weight=0.1 if stage_one else 1.0,
        )
    elif recipe == "plucker_ray":
        model = dataclasses.replace(model, ray_enc_type=True, ray_input_mode="plucker", disable_geometric_augs=True)
    return TrainConfig(
        name=f"pi05_openarm_v1_{recipe}" + (f"_stage{stage}" if stage else ""),
        model=model,
        data=LeRobotOpenArmV1DataConfig(use_pi3x=distill),
        pytorch_weight_path=weights,
        trainable_prefixes=("cross_view_fusion", "ray_embed", "aux_point_head") if stage_one else (),
        batch_size=8,
        num_train_steps=steps,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500 if stage_one else 1000, peak_lr=2.5e-5, decay_steps=steps, decay_lr=2.5e-6
        ),
        ema_decay=0.99,
        save_interval=2500,
        keep_period=5000,
    )


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    _openarm_v1("baseline"),
    _openarm_v1("spatial_forcing"),
    _openarm_v1("plucker_ray"),
    _openarm_v1("g3vla", 1),
    _openarm_v1("g3vla", 2),
    _openarm_v1("noprope", 1),
    _openarm_v1("noprope", 2),
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    # ---------- add new config for libero_cam  ----------
    TrainConfig(
        name="pi0_libero_cam",
        model=pi0_config.Pi0Config(pose_enc_type="null"),  # -------- add here  --------
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,  # --------------------- I have changed it here ---------------------
            include_cam_extrinsics=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_full_finetune",
        model=pi0_config.Pi0Config(
            pose_enc_type="absolute_pose",
            cross_view=cross_view_config.CrossViewFusionConfig(type="simple"),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_full_finetune_standard",
        model=pi0_config.Pi0Config(
            pose_enc_type="absolute_pose",
            cross_view=cross_view_config.CrossViewFusionConfig(type="standard"),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Camera-aware pi0 (pi3x pattern): ViewEmbedding + Ray Embedding (intrinsics)
    # + PRoPE (extrinsics) on top of the standard CrossViewFusion with aa_order="fg".
    # aa_order="fg" exposes a single global block, so prope_layer_idx=(0,) injects
    # one PRoPEBlock after it. New modules (cross_view_fusion, ray_embed,
    # view_embedding, pose_inject_blocks) train from scratch; backbone stays
    # warm-started from pi0_base.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Architecture ablation A5: pi0_libero_cam_pytorch_prope_ray_view with
    # ray_enc_type=False (drop the per-pixel ray embedding). PRoPE + standard
    # cross-view fusion stay on; no distillation. Isolates the contribution of
    # the ray embedding alone vs. PRoPE + cross-view fusion.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_view",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Architecture ablation A6: pi0_libero_cam_pytorch_prope_ray_view with PRoPE
    # disabled (pose_enc_type="null", prope_layer_idx=()). Ray embedding +
    # standard cross-view fusion (with 2D RoPE) stay on; no distillation.
    # Isolates the contribution of PRoPE alone vs. ray + cross-view fusion.
    TrainConfig(
        name="pi0_libero_cam_pytorch_ray_view",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(),
            ),
            disable_geometric_augs=True,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Same backbone + distillation as `_distill`, but the AuxPointHead emits at the
    # full 224x224 resolution via a Pi3X-style ConvHead upsampler. Pair with a cache
    # generated by `cache_pi3x_targets.py --output-resolution 224` (~52 GB on disk).
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Two-stage curriculum for the full-res Pi3X distillation recipe.
    #
    # Stage 1 (5k steps): aux-dominant warmup. action_loss_weight=0.1 keeps the
    # action heads warming up; aux_point_head.loss_weight=1.0 is the primary signal
    # that shapes cross_view_fusion / ray_embed / aux_point_head. Init from
    # pi0_base.
    #
    # Stage 2 (30k steps): action-dominant fine-tune. action_loss_weight=1.0 takes
    # over; aux remains as a regularizer at loss_weight=0.05. Init from Stage 1's
    # final checkpoint via `pytorch_weight_path` (set manually before launch).
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        # Stage 1 trains ONLY the genuinely-new modules under aux dominance. The
        # pi0_base backbone (paligemma + gemma_expert) AND the pretrained action
        # heads (state_proj, action_in_proj, action_out_proj, action_time_mlp_*)
        # all stay at their pi0_base values. The small `action_loss_weight=0.1`
        # term still propagates gradient back through the frozen action+expert
        # path into `cross_view_fusion`, giving it a hint of its eventual
        # cross-view-fusion job during Stage 1 -- weights that stay frozen
        # don't update, but gradient still flows. Stage 2 omits this list
        # entirely -> full unfreeze.
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 1 variant that warm-starts `ray_embed` from Pi3X's pretrained
    # `ray_embed.proj` weights (first 1024 of 1152 output channels copied at
    # full scale; remaining 128 stay zero). Run `scripts/dump_pi3x_ray_embed.py`
    # once before launching to produce the .pt file at the path below.
    # Stage 2 unchanged: just point its `--pytorch_weight_path` at this Stage 1's
    # final ckpt; the trained ray_embed travels with it.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1_pi3xray",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            # Shipped in-repo at assets/pi3x_init/ray_embed.pt (~1.6 MB).
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 1 variant aligned with the deeper fgfg Stage 2 recipe. This keeps
    # the Stage 1 loss curriculum / trainable-prefix freeze, but matches
    # Stage 2's cross-view topology up front so the full fusion stack can be
    # pretrained under aux dominance before the action-dominant fine-tune.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1_fgfg_pi3xray",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 1 mixed-target variant: same fgfg + Pi3X ray-init architecture, but
    # the auxiliary point target is selected per sample from 50% simulator-GT
    # cache and 50% Pi3X cache.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1_gtmix",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_object_cam_v3_aligned"),
            point_target_gt_ratio=0.5,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 1 best-practice dual-loss variant: keep GT and Pi3X targets separate
    # and optimize alpha * L(pred, GT) + (1-alpha) * L(pred, Pi3X), with each loss
    # doing its own Pi3X-style scale alignment.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1_gtdual",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_object_cam_v3_aligned"),
            point_target_gt_ratio=0.5,
            point_target_mix_mode="dual_loss",
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        # IMPORTANT: replace this with the actual Stage 1 final checkpoint path before
        # launching Stage 2, e.g.:
        #   "/path/to/openpi/checkpoints/.../<exp_name>_s1/5000"
        # Override from the CLI with `--pytorch_weight_path <path>`.
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Capacity-matched, no-geometry/no-teacher control for the main G3VLA
    # architecture. At inference it has exactly the same added parameter count:
    # the main fg + PRoPE stack (frame + global + pose-inject blocks) is replaced
    # by fgg (frame + two ordinary global blocks), whose block shapes and parameter
    # counts are identical. The ray PatchEmbed is retained but sees only a fixed
    # normalized 2D grid rather than K^{-1}p. No K/T, Pi3X/GT cache, PRoPE, or
    # auxiliary point head is used. Stage 1 warms only the matched added modules
    # from action labels; Stage 2 then fine-tunes the full policy.
    TrainConfig(
        name="pi0_libero_capacity_matched_nogeom_4suite_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            ray_input_mode="fixed_2d",
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgg",
                prope_layer_idx=(),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
        ),
    ),
    TrainConfig(
        name="pi0_libero_capacity_matched_nogeom_4suite_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            ray_input_mode="fixed_2d",
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgg",
                prope_layer_idx=(),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_cam_v2_aligned"),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_cam_v2_aligned"),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # GT-scale-aligned Pi3X ("gtscale"): the Pi3X teacher with its per-(cam,frame)
    # log-depth offset corrected to the metric GT scale (built by
    # scripts/cache_pi3x_gtscale_targets.py). It is a Pi3X-format cache, so it goes
    # through pi3x_targets_root / the single-teacher Pi3xLiberoTargetLoader path with
    # legacy_conf_mse — the direct log-z MSE that actually supervises the baked-in
    # metric scale (do NOT switch to pi3x_local_pointmap, whose self scale-align
    # would cancel it). Identical to the pi3x stage1/stage2 recipe except the cache
    # root. Isolates how much of GT-only's edge over Pi3X is pure depth-scale.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1_gtscale",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2_gtscale"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtscale",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2_gtscale"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_1stage",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # --- Ablations on top of the 4-suite camera-aware recipe -----------------
    # All three ablation pairs below share the data / schedule / cache layout
    # with `pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage{1,2}`
    # so results are directly comparable. Only the camera-aware feature surface
    # (backbone, ray_embed, PRoPE) differs.
    #
    # Ablation 1: Pi0.5 backbone (pi05=True) instead of Pi0 -- camera-aware
    # stack (PRoPE + ray_embed + cross-view fusion + aux point head) is left
    # ON. Stage 1 loads pi05_base; Stage 2 should be launched with
    # --pytorch_weight_path pointing at the final Stage 1 checkpoint.
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1_gtonly",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_cam_v2_aligned"),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_gtonly",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_cam_v2_aligned"),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    # Baseline for Ablation 1: pi0.5 backbone, single-stage full finetune,
    # geometry stack OFF. Apples-to-apples comparison against
    # `pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2`:
    # same data (libero_cam_v2), same trainer (PyTorch), same step count
    # (30k), same assets — only the camera-aware modules are removed.
    TrainConfig(
        name="pi05_libero_cam_pytorch_full_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    # Pi0.5 camera-aware recipe with the official pi05_libero training
    # hyperparameters. The camera-aware stack is still trained in two stages:
    # stage 1 warms up only the newly added geometry modules, while stage 2
    # fine-tunes the full model from the stage 1 checkpoint.
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1_officialhp",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_officialhp",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    # Same Pi0.5 camera-aware 4-suite recipe as above, but enables the PyTorch
    # train-time base-camera geometric augmentation path. This is a small
    # pixel-space perturbation (5% crop + +/-5 degree rotation) with intrinsics
    # updated; it is not a simulator-rendered camera viewpoint shift.
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage1_smallaug",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=False,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_stage2_smallaug",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=False,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    # Ablation 2: turn OFF ray_embed (ray_enc_type=False) -- keep PRoPE,
    # cross-view fusion, and the auxiliary point head. Camera extrinsics are
    # still needed by PRoPE so `include_cam_extrinsics=True` stays. The
    # `ray_embed` prefix is dropped from `trainable_prefixes` because the
    # module is not constructed when `ray_enc_type=False`.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_view_distill_fullres_4suite_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_view_distill_fullres_4suite_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Ablation 3: turn OFF PRoPE -- keep ray_embed, cross-view fusion, and
    # the auxiliary point head. Both `pose_enc_type="null"` AND
    # `prope_layer_idx=()` are required: the cross-view PRoPE block is only
    # inserted when `pose_enc_type == "prope"`, but clearing
    # `prope_layer_idx` keeps the intent explicit.
    TrainConfig(
        name="pi0_libero_cam_pytorch_ray_view_distill_fullres_4suite_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_ray_view_distill_fullres_4suite_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Ablation 4: remove the cross-view fusion stack. PRoPE lives inside that
    # stack, so pose_enc_type must also be "null"; the intrinsic ray embedding
    # and per-view auxiliary point supervision remain enabled. Stage 1 trains
    # only those two remaining geometry modules before the same Stage-2 full
    # finetuning schedule used by the main model.
    TrainConfig(
        name="pi0_libero_cam_pytorch_ray_distill_fullres_4suite_nocross_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_libero_cam_pytorch_ray_distill_fullres_4suite_nocross_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_cam_v2"),
            pi3x_cache_legacy_flip=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Stage 2 variant with a deeper cross-view fusion: aa_order="fgfg" (two
    # frame-global pairs) and PRoPE injected after BOTH global blocks
    # (prope_layer_idx=(0, 1)). Everything else mirrors
    # `_prope_ray_view_distill_fullres_stage2`.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage2_fgfg",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
            # Warm-start ray_embed from Pi3X weights (same as the stage1_pi3xray variant).
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
        ),
        # As with the base stage2 recipe, override --pytorch_weight_path with the
        # actual Stage 1 checkpoint at launch time.
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Stage 2 counterpart for the 50/50 simulator-GT + Pi3X mixed target recipe.
    # Override --pytorch_weight_path with the final Stage 1 gtmix checkpoint.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage2_gtmix",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_object_cam_v3_aligned"),
            point_target_gt_ratio=0.5,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Stage 2 counterpart for the best-practice dual-loss recipe. Override
    # --pytorch_weight_path with the final Stage 1 gtdual checkpoint.
    TrainConfig(
        name="pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage2_gtdual",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=True,
            pi3x_targets_root=str(LOCAL_OPENPI_CACHE / "pi3x_targets_224" / "libero_object_cam_v3"),
            pi3x_cache_legacy_flip=True,
            gt_point_targets_root=str(LOCAL_OPENPI_CACHE / "gt_point_targets_224" / "libero_object_cam_v3_aligned"),
            point_target_gt_ratio=0.5,
            point_target_mix_mode="dual_loss",
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Baseline counterpart to `_prope_ray_view_distill_fullres_stage2`. Mirrors
    # the same `Pi0Config` field surface and the same training schedule, but
    # every camera-aware / Pi3X knob is set to its off/default value, geometric
    # augs are off, and camera extrinsics are NOT passed through. Use this as
    # the A/B baseline when ablating the new architecture against Stage 2.
    TrainConfig(
        name="pi0_libero_4suite_pytorch_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_cam_v2",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_cam_v2",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_object_pytorch_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero_object_cam_v3",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero_object_cam_v3",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    # Real-robot UR5 baseline. This intentionally uses its own DataConfig
    # factory so local-dataset quirks do not leak into LIBERO or RoboTwin.
    TrainConfig(
        name="pi0_ur5_real_robot_pytorch_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_ur5_real_robot_pytorch_baseline",
        model=pi0_config.Pi0Config(
            pi05=True,
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi05_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_ur5_real_robot_pytorch_cross_attn_fg_distill_stage1_hard",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
            pi3x_targets_root=_get_pi3x_targets_root("ur5_lab_test_tube_camera_shifts", resolution=224),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_ur5_real_robot_pytorch_cross_attn_fg_distill_stage2_hard",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
            pi3x_targets_root=_get_pi3x_targets_root("ur5_lab_test_tube_camera_shifts", resolution=224),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_ur5_real_robot_pytorch_cross_attn_fg_distill_stage1_hard",
        model=pi0_config.Pi0Config(
            pi05=True,
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi05_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
            pi3x_targets_root=_get_pi3x_targets_root("ur5_lab_test_tube_camera_shifts", resolution=224),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_ur5_real_robot_pytorch_cross_attn_fg_distill_stage2_hard",
        model=pi0_config.Pi0Config(
            pi05=True,
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRealRobotUR5DataConfig(
            repo_id="ur5_lab_test_tube_camera_shifts",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi05_ur5_real_robot"),
                asset_id="ur5_lab_test_tube_camera_shifts",
            ),
            base_config=DataConfig(prompt_from_task=True),
            pi3x_targets_root=_get_pi3x_targets_root("ur5_lab_test_tube_camera_shifts", resolution=224),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero",
            base_config=DataConfig(prompt_from_task=True),
            # This flag determines whether we load the prompt (i.e. the task instruction) from the
            # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
            # a field called ``prompt`` in the input dict. The recommended setting is True.
            extra_delta_transform=False,  # --------------------- I have changed it here ---------------------
            include_cam_extrinsics=False,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_pytorch_full_finetune",
        model=pi0_config.Pi0Config(),
        data=LeRobotLiberoDataConfig(
            repo_id=f"{HF_NAME}/libero",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id=f"{HF_NAME}/libero",
            ),
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi0_robotwin",
        model=pi0_config.Pi0Config(),
        data=LeRobotRobotwinDataConfig(
            repo_id="lerobot/robotwin_unified",
            base_config=DataConfig(prompt_from_task=True),
        ),
        assets_base_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        batch_size=32,
    ),
    # ---------- RoboTwin2.0 cam-aware + Pi3X mixed-GT distillation ----------
    # Bare cam-aware variant (PRoPE + ray encoder, fgfg cross-view fusion). 3-cam
    # bimanual aloha-agilex setup. No distillation. Use as the smoke / A-B sanity
    # config before kicking off the two-stage distillation chain.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # ---------- Vanilla Pi3X-only distillation (mirrors LIBERO base recipe) ----------
    # Stage 1 (5k): Pi3X-only point-head distillation. Single-block cross-view fusion
    # (aa_order="fg", prope on layer 0). Backbone frozen. Same numbers as
    # `pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage1`.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 2 (30k): unfreeze; action_loss_weight=1.0, aux_point_head.loss_weight=0.05.
    # Same fg/prope_layer=(0,) shape as Stage 1. Warm-start from Stage 1 final ckpt
    # via `--pytorch_weight_path`. Same numbers as
    # `pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_stage2`.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # ---------- Cam-aware no-distillation ablation ----------
    # Same single-block fg PRoPE/ray/cross-view shape as the Pi3X-only stage1/2
    # recipe, but with the auxiliary point-head distillation loss disabled. This
    # isolates whether the negative transfer comes from the geometry architecture
    # itself or from forcing the new modules to match Pi3X targets.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_nodistill_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
        ),
    ),
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_nodistill_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # ---------- Pi3X + simulator-GT mixed dual-loss variant (deeper fgfg fusion) ----------
    # Stage 1 (5k): freeze backbone; train only cross_view_fusion + ray_embed +
    # aux_point_head with dual-loss alpha*L(GT) + (1-alpha)*L(Pi3X), alpha=0.5,
    # action_loss_weight=0.1.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtdual",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
            point_target_gt_ratio=0.5,
            point_target_mix_mode="dual_loss",
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 2 (30k): unfreeze; action_loss_weight=1.0, aux_point_head.loss_weight=0.05,
    # warm-start from Stage 1 final ckpt via --pytorch_weight_path.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtdual",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
            point_target_gt_ratio=0.5,
            point_target_mix_mode="dual_loss",
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # GT-only counterpart of `..._stage1_gtdual`: Sapien-GT supervises all three
    # views (agent, wrist, right_wrist) with no Pi3X teacher. Drops `pi3x_targets_root`
    # so LeRobotRobotwinCamDataConfig.create routes through the `elif self.gt_point_targets_root
    # is not None` branch — a MixedPointTargetLoader with gt_ratio=1.0 (effectively GT-only).
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 2 (30k) GT-only: unfreeze; action_loss_weight=1.0,
    # aux_point_head.loss_weight=0.05. Warm-start from stage1_gtonly final ckpt
    # via --pytorch_weight_path.
    TrainConfig(
        name="pi0_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # A/B baseline counterpart: pose_enc=null, ray_enc off, no cross-view fusion,
    # no point head, no extrinsics fed in. Same action schedule as stage 2.
    TrainConfig(
        name="pi0_robotwin_cam_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # Pi0.5 RoboTwin counterparts. These keep the RoboTwin data, augmentation,
    # point-target, and two-stage schedules aligned with the Pi0 recipes above;
    # only the backbone/base checkpoint changes to pi05_base.
    TrainConfig(
        name="pi05_robotwin_cam_prope_ray_view_distill_fullres_stage1",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_robotwin_cam_prope_ray_view_distill_fullres_stage2",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    TrainConfig(
        name="pi05_robotwin_cam_prope_ray_view_distill_fullres_stage1_gtonly",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi05_robotwin_cam_prope_ray_view_distill_fullres_stage2_gtonly",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fgfg",
                prope_layer_idx=(0, 1),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            gt_point_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/gt_point_targets_224/robotwin_beat_block_hammer_demo_clean_camaware_50"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    TrainConfig(
        name="pi05_robotwin_cam_baseline",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robotwin/beat_block_hammer_demo_clean_camaware_50",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    TrainConfig(
        name="pi05_robotwin_cam_spatial_forcing",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robodojo/insert_tubes_mv_100",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robodojo/insert_tubes_mv_100",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=False,
            pi3x_targets_root=str(
                LOCAL_GEO_ROOT / ".cache/openpi/pi3x_targets_224/robodojo_insert_tubes_mv_100"
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    TrainConfig(
        name="pi05_robotwin_cam_plucker_ray",
        model=pi0_config.Pi0Config(
            pi05=True,
            discrete_state_input=False,
            pose_enc_type="null",
            ray_enc_type=True,
            ray_input_mode="plucker",
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobotwinCamDataConfig(
            repo_id="robodojo/insert_tubes_mv_100",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robodojo/insert_tubes_mv_100",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi05_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    #
    # RoboCasa365 (PandaOmron, single-arm Franka + mobile base) — cam-aware Pi3X
    # distillation recipes. Action layout (12-d):
    #     [base_motion(4), control_mode(1), eef_pos(3), eef_rot(3), gripper(1)]
    # For the first atomic PnP/OpenDrawer sweep we leave use_delta_joint_actions
    # at the default (False) so the model predicts the absolute eef target
    # already stored in the LeRobot row. Flip to True once we confirm the
    # absolute-target path trains.
    #
    # Stage 1: train only new geometry / distillation modules; warm-start
    # ray_embed from the Pi3X-init weights; 5k steps.
    TrainConfig(
        name="pi0_robocasa365_cam_prope_ray_view_distill_fullres_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa365/OpenDrawer_target_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robocasa365/OpenDrawer_target_human_camaware",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robocasa365_OpenDrawer_target_human_camaware"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    # Stage 2: unfreeze full policy; restore action_loss_weight=1.0; keep aux
    # geometry loss as a weak regularizer at 0.05; 30k steps; warm-start from
    # stage1 final checkpoint via --pytorch_weight_path on the launcher.
    TrainConfig(
        name="pi0_robocasa365_cam_prope_ray_view_distill_fullres_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                output_resolution=224,
            ),
            ray_embed_pi3x_init_path=str(
                pathlib.Path(__file__).resolve().parents[3] / "assets" / "pi3x_init" / "ray_embed.pt"
            ),
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa365/OpenDrawer_target_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robocasa365/OpenDrawer_target_human_camaware",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=True,
            pi3x_targets_root=str(
                pathlib.Path(
                    "~/.cache/openpi/pi3x_targets_224/robocasa365_OpenDrawer_target_human_camaware"
                ).expanduser()
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # A/B baseline: pose_enc=null, ray_enc off, no cross-view fusion, no point
    # head, no extrinsics. Same action schedule as stage 2. Used for the
    # apples-to-apples Pi0 vs Pi0+cam-aware comparison.
    TrainConfig(
        name="pi0_robocasa365_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa365/OpenDrawer_target_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(LOCAL_GEO_ROOT / "pi0_libero"),
                asset_id="robocasa365/OpenDrawer_target_human_camaware",
            ),
            base_config=DataConfig(prompt_from_task=True),
            include_cam_extrinsics=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    #
    # RoboCasa v0 / human50 24-task bundle, using the same full-resolution
    # Pi3X-only distillation recipe as
    # `pi0_libero_cam_pytorch_prope_ray_view_distill_fullres_4suite_{stage1,stage2}`.
    # The bundle has only agentview_left + eye_in_hand, so right_wrist is padded.
    TrainConfig(
        name="pi0_robocasa24_all24_cam_prope_ray_view_distill_fullres_stage1",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa24/all24_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(ROBOCASA24_ASSETS_DIR),
                asset_id="robocasa24/all24_human_camaware",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                local_dataset_root=str(ROBOCASA24_LEROBOT_ROOT),
            ),
            include_cam_extrinsics=True,
            include_right_agentview=False,
            pi3x_targets_root=str(ROBOCASA24_PI3X_TARGETS_ROOT),
            point_target_cams=(
                ("base", "base"),
                ("left_wrist", "wrist"),
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_robocasa24_all24_cam_prope_ray_view_distill_fullres_stage2",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa24/all24_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(ROBOCASA24_ASSETS_DIR),
                asset_id="robocasa24/all24_human_camaware",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                local_dataset_root=str(ROBOCASA24_LEROBOT_ROOT),
            ),
            include_cam_extrinsics=True,
            include_right_agentview=False,
            pi3x_targets_root=str(ROBOCASA24_PI3X_TARGETS_ROOT),
            point_target_cams=(
                ("base", "base"),
                ("left_wrist", "wrist"),
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_robocasa24_all24_cam_prope_ray_view_distill_fullres_stage1_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=0.1,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=1.0,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa24/all24_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(ROBOCASA24_ASSETS_DIR),
                asset_id="robocasa24/all24_human_camaware",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                local_dataset_root=str(ROBOCASA24_LEROBOT_ROOT),
            ),
            include_cam_extrinsics=True,
            include_right_agentview=False,
            gt_point_targets_root=str(ROBOCASA24_GT_TARGETS_ROOT),
            point_target_cams=(
                ("base", "base"),
                ("left_wrist", "wrist"),
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2.5e-5,
            decay_steps=5_000,
            decay_lr=2.5e-6,
        ),
        trainable_prefixes=(
            "cross_view_fusion",
            "ray_embed",
            "aux_point_head",
        ),
    ),
    TrainConfig(
        name="pi0_robocasa24_all24_cam_prope_ray_view_distill_fullres_stage2_gtonly",
        model=pi0_config.Pi0Config(
            pose_enc_type="prope",
            ray_enc_type=True,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(
                type="standard",
                aa_order="fg",
                prope_layer_idx=(0,),
            ),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(
                enabled=True,
                loss_weight=0.05,
                loss_type="legacy_conf_mse",
                legacy_conf_threshold=0.1,
                output_resolution=224,
            ),
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa24/all24_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(ROBOCASA24_ASSETS_DIR),
                asset_id="robocasa24/all24_human_camaware",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                local_dataset_root=str(ROBOCASA24_LEROBOT_ROOT),
            ),
            include_cam_extrinsics=True,
            include_right_agentview=False,
            gt_point_targets_root=str(ROBOCASA24_GT_TARGETS_ROOT),
            point_target_cams=(
                ("base", "base"),
                ("left_wrist", "wrist"),
            ),
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_robocasa24_all24_baseline",
        model=pi0_config.Pi0Config(
            pose_enc_type="null",
            ray_enc_type=False,
            view_enc_type=False,
            cross_view=cross_view_config.CrossViewFusionConfig(type="none"),
            disable_geometric_augs=True,
            action_loss_weight=1.0,
            aux_point_head=point_head_config.AuxPointHeadConfig(enabled=False),
            ray_embed_pi3x_init_path=None,
            ray_embed_pi3x_init_scale=1.0,
        ),
        data=LeRobotRobocasaCamDataConfig(
            repo_id="robocasa24/all24_human_camaware",
            assets=AssetsConfig(
                assets_dir=str(ROBOCASA24_ASSETS_DIR),
                asset_id="robocasa24/all24_human_camaware",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                local_dataset_root=str(ROBOCASA24_LEROBOT_ROOT),
            ),
            include_cam_extrinsics=False,
            include_right_agentview=False,
        ),
        pytorch_weight_path=str(LOCAL_GEO_ROOT / "pi0_base"),
        num_train_steps=30_000,
        batch_size=8,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

# Share the full PyTorch training recipes, including the stage-one schedule and freeze policy.
for _recipe in ("baseline", "cross_attn_fg_distill_stage1", "cross_attn_fg_distill_stage2"):
    _distill = _recipe != "baseline"
    _ur5_name = f"pi05_ur5_real_robot_pytorch_{_recipe}" + ("_hard" if _distill else "")
    _CONFIGS.append(
        dataclasses.replace(
            next(cfg for cfg in _CONFIGS if cfg.name == _ur5_name),
            name=f"pi05_openarm_real_robot_{_recipe}",
            data=LeRobotOpenArmDataConfig(
                pi3x_targets_root=_get_pi3x_targets_root("openarm", resolution=224) if _distill else None,
            ),
        )
    )

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
