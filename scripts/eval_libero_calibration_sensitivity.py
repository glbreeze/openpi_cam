"""Paired, fixed-noise calibration sensitivity probe for a trained LIBERO policy.

The probe holds images, robot state, prompt, and diffusion noise fixed while
changing only the reported camera calibration. It records changes in the ray
embedding, post-cross-view-fusion features, and denormalized action chunks. A
second diffusion-noise sample provides a natural action-variation reference.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Any

import numpy as np
from openpi_client import image_tools
import torch
import tyro

from examples.libero import main as libero_main
from examples.libero.calibration_perturbation import PerturbationState
from examples.libero.calibration_perturbation import apply_calibration_perturbation
from examples.libero.calibration_perturbation import perturbation_spec
from openpi.policies import policy_config
from openpi.training import config as training_config

DEFAULT_MODES = (
    "intrinsics_focal_0.9",
    "extrinsics_wrist_2cm_2deg",
    "intrinsics_both_identity",
    "intrinsics_both_random_episode",
    "extrinsics_both_random_episode",
    "calibration_all_identity",
    "calibration_all_random_episode",
)


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str
    checkpoint_dir: str
    output_path: str
    suite_names: tuple[str, ...] = ("libero_spatial", "libero_object")
    init_states_per_task: int = 2
    resize_size: int = 224
    num_steps_wait: int = 10
    seed: int = 7
    modes: tuple[str, ...] = DEFAULT_MODES


def _collect_observations(args: Args) -> list[dict[str, Any]]:
    benchmark_dict = libero_main.benchmark.get_benchmark_dict()
    samples: list[dict[str, Any]] = []

    for suite_name in args.suite_names:
        task_suite = benchmark_dict[suite_name]()
        for task_id in range(task_suite.n_tasks):
            task = task_suite.get_task(task_id)
            initial_states = libero_main._load_task_init_states(task)  # noqa: SLF001
            env, task_description = libero_main._get_libero_env(  # noqa: SLF001
                task, libero_main.LIBERO_ENV_RESOLUTION, args.seed
            )
            try:
                for init_state_idx in range(args.init_states_per_task):
                    env.reset()
                    obs = env.set_init_state(initial_states[init_state_idx])
                    for _ in range(args.num_steps_wait):
                        obs, *_ = env.step(libero_main.LIBERO_DUMMY_ACTION)

                    image = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_image = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    image = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(image, args.resize_size, args.resize_size)
                    )
                    wrist_image = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_image, args.resize_size, args.resize_size)
                    )
                    samples.append(
                        {
                            "suite": suite_name,
                            "task_id": task_id,
                            "init_state_idx": init_state_idx,
                            "task_description": str(task_description),
                            "image": image,
                            "wrist_image": wrist_image,
                            "state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    libero_main._quat2axisangle(  # noqa: SLF001
                                        obs["robot0_eef_quat"].copy()
                                    ),
                                    obs["robot0_gripper_qpos"],
                                )
                            ).astype(np.float32),
                            "agent_extrinsic": libero_main._get_camera_extrinsic(  # noqa: SLF001
                                env, "agentview"
                            ),
                            "wrist_extrinsic": libero_main._get_camera_extrinsic(  # noqa: SLF001
                                env, "robot0_eye_in_hand"
                            ),
                            "agent_intrinsic": libero_main._get_camera_intrinsic(  # noqa: SLF001
                                env, "agentview", args.resize_size, args.resize_size
                            ),
                            "wrist_intrinsic": libero_main._get_camera_intrinsic(  # noqa: SLF001
                                env, "robot0_eye_in_hand", args.resize_size, args.resize_size
                            ),
                        }
                    )
            finally:
                env.close()
    return samples


def _policy_input(sample: dict[str, Any], mode: str, seed: int) -> dict[str, Any]:
    agent_k, wrist_k, agent_t, wrist_t = apply_calibration_perturbation(
        mode,
        sample["agent_intrinsic"],
        sample["wrist_intrinsic"],
        sample["agent_extrinsic"],
        sample["wrist_extrinsic"],
        state=PerturbationState(random_seed=seed),
    )
    return {
        "observation/image": sample["image"],
        "observation/wrist_image": sample["wrist_image"],
        "observation/state": sample["state"],
        "observation/agent_extrinsic": agent_t,
        "observation/wrist_extrinsic": wrist_t,
        "observation/agent_intrinsic": agent_k,
        "observation/wrist_intrinsic": wrist_k,
        "prompt": sample["task_description"],
    }


def _first_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, tuple | list):
        for item in value:
            try:
                return _first_tensor(item)
            except TypeError:
                pass
    if isinstance(value, dict):
        for item in value.values():
            try:
                return _first_tensor(item)
            except TypeError:
                pass
    raise TypeError(f"Hook output does not contain a tensor: {type(value)!r}")


def _comparison(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    delta = candidate - reference
    reference_rms = float(np.sqrt(np.mean(reference**2)))
    rmse = float(np.sqrt(np.mean(delta**2)))
    ref_flat = reference.reshape(-1)
    candidate_flat = candidate.reshape(-1)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(candidate_flat))
    cosine = float(np.dot(ref_flat, candidate_flat) / denom) if denom > 0.0 else 1.0
    return {
        "rmse": rmse,
        "relative_rmse": rmse / max(reference_rms, 1e-12),
        "cosine": cosine,
    }


def _aggregate(records: list[dict[str, Any]], modes: tuple[str, ...]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group_name, suite_name in (("all", None), *((name, name) for name in sorted({r["suite"] for r in records}))):
        grouped = [record for record in records if suite_name is None or record["suite"] == suite_name]
        group_summary: dict[str, Any] = {"num_samples": len(grouped), "conditions": {}}
        for mode in modes:
            rows = [record["conditions"][mode] for record in grouped]
            metric_names = sorted(rows[0]) if rows else []
            mode_summary = {}
            for metric_name in metric_names:
                values = np.asarray([row[metric_name] for row in rows], dtype=np.float64)
                mode_summary[metric_name] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "median": float(np.median(values)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            group_summary["conditions"][mode] = mode_summary
        output[group_name] = group_summary
    return output


def run(args: Args) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    for mode in args.modes:
        perturbation_spec(mode)

    logging.info("Collecting fixed LIBERO observations before loading the policy")
    samples = _collect_observations(args)
    logging.info("Collected %d observations", len(samples))

    config = training_config.get_config(args.config_name)
    policy = policy_config.create_trained_policy(
        config,
        pathlib.Path(args.checkpoint_dir),
        pytorch_device="cuda",
    )
    model = policy._model  # noqa: SLF001  # Deliberately instrument frozen inference.
    model.eval()

    capture: dict[str, np.ndarray] = {}

    def capture_hook(name: str):
        def hook(_module, _inputs, output):
            capture[name] = _first_tensor(output).detach().float().cpu().numpy()

        return hook

    ray_handle = model.paligemma_with_expert.ray_embed.register_forward_hook(capture_hook("ray"))
    fusion_handle = model.paligemma_with_expert.cross_view_fusion.register_forward_hook(
        capture_hook("fusion")
    )

    records: list[dict[str, Any]] = []
    try:
        action_horizon = int(model.config.action_horizon)
        action_dim = int(model.config.action_dim)
        for sample_idx, sample in enumerate(samples):
            sample_seed = args.seed * 1_000_003 + sample["task_id"] * 10_007 + sample["init_state_idx"]
            noise_rng = np.random.default_rng(sample_seed)
            fixed_noise = noise_rng.standard_normal((action_horizon, action_dim)).astype(np.float32)
            alternate_noise = noise_rng.standard_normal((action_horizon, action_dim)).astype(np.float32)

            capture.clear()
            clean_output = policy.infer(_policy_input(sample, "none", sample_seed), noise=fixed_noise)
            clean_action = np.asarray(clean_output["actions"], dtype=np.float32)
            clean_ray = capture["ray"].copy()
            clean_fusion = capture["fusion"].copy()

            capture.clear()
            repeated_output = policy.infer(_policy_input(sample, "none", sample_seed), noise=fixed_noise)
            repeat_action = np.asarray(repeated_output["actions"], dtype=np.float32)
            repeat_action_rmse = _comparison(clean_action, repeat_action)["rmse"]

            capture.clear()
            noisy_output = policy.infer(_policy_input(sample, "none", sample_seed), noise=alternate_noise)
            noisy_action = np.asarray(noisy_output["actions"], dtype=np.float32)
            diffusion_action_rmse = _comparison(clean_action, noisy_action)["rmse"]

            condition_records: dict[str, dict[str, float]] = {}
            for mode in args.modes:
                capture.clear()
                output = policy.infer(_policy_input(sample, mode, sample_seed), noise=fixed_noise)
                action = np.asarray(output["actions"], dtype=np.float32)
                action_metrics = _comparison(clean_action, action)
                first_five_metrics = _comparison(clean_action[:5], action[:5])
                ray_metrics = _comparison(clean_ray, capture["ray"])
                fusion_metrics = _comparison(clean_fusion, capture["fusion"])
                condition_records[mode] = {
                    "action_rmse": action_metrics["rmse"],
                    "action_relative_rmse": action_metrics["relative_rmse"],
                    "action_cosine": action_metrics["cosine"],
                    "action_first5_rmse": first_five_metrics["rmse"],
                    "action_to_diffusion_noise_ratio": action_metrics["rmse"]
                    / max(diffusion_action_rmse, 1e-12),
                    "ray_relative_rmse": ray_metrics["relative_rmse"],
                    "ray_cosine": ray_metrics["cosine"],
                    "fusion_relative_rmse": fusion_metrics["relative_rmse"],
                    "fusion_cosine": fusion_metrics["cosine"],
                }

            records.append(
                {
                    "suite": sample["suite"],
                    "task_id": sample["task_id"],
                    "init_state_idx": sample["init_state_idx"],
                    "task_description": sample["task_description"],
                    "clean_repeat_action_rmse": repeat_action_rmse,
                    "clean_diffusion_noise_action_rmse": diffusion_action_rmse,
                    "conditions": condition_records,
                }
            )
            logging.info(
                "Completed sample %d/%d: %s task=%d init=%d",
                sample_idx + 1,
                len(samples),
                sample["suite"],
                sample["task_id"],
                sample["init_state_idx"],
            )
    finally:
        ray_handle.remove()
        fusion_handle.remove()

    result = {
        "experiment": "paired_fixed_noise_calibration_sensitivity",
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "seed": args.seed,
        "suite_names": list(args.suite_names),
        "init_states_per_task": args.init_states_per_task,
        "num_samples": len(records),
        "modes": [perturbation_spec(mode) for mode in args.modes],
        "aggregate": _aggregate(records, args.modes),
        "records": records,
    }
    output_path = pathlib.Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    logging.info("Wrote %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    run(tyro.cli(Args))
