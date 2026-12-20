import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models.cross_view_config import CrossViewFusionConfig
from openpi.models.point_head_config import AuxPointHeadConfig
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # ------ NEW CONFIGS ------
    cross_view: CrossViewFusionConfig = dataclasses.field(default_factory=CrossViewFusionConfig)
    aux_point_head: AuxPointHeadConfig = dataclasses.field(default_factory=AuxPointHeadConfig)
    pose_enc_type: str = "null"  # "null" | "relative_pose" | "absolute_pose" | "prope"
    ray_enc_type: bool = False
    # Input presented to the ray-projection module. ``camera`` uses K^{-1}p as
    # in G3VLA; ``fixed_2d`` uses only a deterministic normalized image grid and
    # therefore carries no camera-calibration information. The latter is used
    # by the parameter-matched no-geometry control.
    ray_input_mode: str = "camera"  # "camera" | "fixed_2d" | "plucker"
    view_enc_type: bool = False
    # If True, skip random crop + random rotation in the PyTorch train-time image
    # preprocessing (ColorJitter still runs). Intended for camera-aware runs where
    # the zero-init ray_embed / PRoPE modules should learn clean geometric
    # correspondences without per-step K jitter. JAX path currently ignores this.
    disable_geometric_augs: bool = False
    # Multiplier on the action MSE loss term. Used to implement loss-weight
    # curricula: e.g. Stage 1 of the two-stage Pi3X distillation recipe sets this
    # to 0.1 so the auxiliary distillation loss dominates while the action heads
    # warm up. Stage 2 sets it back to 1.0.
    action_loss_weight: float = 1.0
    # Optional path to a .pt file produced by `scripts/dump_pi3x_ray_embed.py`
    # containing Pi3X's pretrained `ray_embed.proj.{weight, bias}`. When set, the
    # `ray_embed` Conv2d's first 1024 output channels are filled from Pi3X (scaled
    # by `ray_embed_pi3x_init_scale`); the remaining 128 channels stay at zero.
    # Pi0Pytorch raises if the file is missing -- silent fallback to zero-init
    # would hide config errors.
    ray_embed_pi3x_init_path: str | None = None
    ray_embed_pi3x_init_scale: float = 1.0

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
