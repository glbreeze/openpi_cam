import numpy as np
import pytest

from examples.libero.calibration_perturbation import PerturbationState
from examples.libero.calibration_perturbation import apply_calibration_perturbation
from examples.libero.calibration_perturbation import perturbation_spec


def _calibration():
    agent_k = np.array([[100.0, 0.0, 50.0], [0.0, 120.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    wrist_k = agent_k + np.diag([10.0, 10.0, 0.0]).astype(np.float32)
    agent_t = np.eye(4, dtype=np.float32)
    wrist_t = np.eye(4, dtype=np.float32)
    wrist_t[:3, 3] = [1.0, 2.0, 3.0]
    return agent_k, wrist_k, agent_t, wrist_t


def test_focal_perturbation_scales_only_focal_lengths():
    inputs = _calibration()
    agent_k, wrist_k, agent_t, wrist_t = apply_calibration_perturbation(
        "intrinsics_focal_1.1", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(agent_k[[0, 1], [0, 1]], [110.0, 132.0])
    np.testing.assert_allclose(wrist_k[[0, 1], [0, 1]], [121.0, 143.0])
    np.testing.assert_allclose(agent_k[:2, 2], inputs[0][:2, 2])
    np.testing.assert_allclose(agent_t, inputs[2])
    np.testing.assert_allclose(wrist_t, inputs[3])


def test_extrinsic_bias_is_right_composed_in_wrist_camera_frame():
    inputs = _calibration()
    _, _, agent_t, wrist_t = apply_calibration_perturbation(
        "extrinsics_wrist_2cm_2deg", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(agent_t, inputs[2])
    np.testing.assert_allclose(wrist_t[:3, 3], [1.02, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(wrist_t[:3, :3]), 1.0, atol=1e-6)


def test_strong_focal_and_principal_point_perturbations():
    inputs = _calibration()
    agent_k, wrist_k, *_ = apply_calibration_perturbation(
        "intrinsics_focal_0.5", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(agent_k[[0, 1], [0, 1]], [50.0, 60.0])
    np.testing.assert_allclose(wrist_k[[0, 1], [0, 1]], [55.0, 65.0])

    agent_k, wrist_k, *_ = apply_calibration_perturbation(
        "intrinsics_principal_40px", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(agent_k[:2, 2], [90.0, 100.0])
    np.testing.assert_allclose(wrist_k[:2, 2], [90.0, 100.0])


def test_strong_translation_and_rotation_are_isolated():
    inputs = _calibration()
    *_, translated_wrist = apply_calibration_perturbation(
        "extrinsics_wrist_trans_20cm", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(translated_wrist[:3, 3], [1.2, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(translated_wrist[:3, :3], np.eye(3), atol=1e-6)

    *_, rotated_wrist = apply_calibration_perturbation(
        "extrinsics_wrist_rot_30deg", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(rotated_wrist[:3, 3], [1.0, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(rotated_wrist[:3, :3]), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        rotated_wrist[:2, :2],
        [[np.sqrt(3.0) / 2.0, -0.5], [0.5, np.sqrt(3.0) / 2.0]],
        atol=1e-6,
    )


def test_frozen_wrist_uses_first_query_for_rest_of_episode():
    inputs = _calibration()
    state = PerturbationState()
    *_, first_wrist = apply_calibration_perturbation(
        "extrinsics_wrist_frozen", *inputs, state=state
    )
    moved_inputs = list(inputs)
    moved_inputs[3] = inputs[3].copy()
    moved_inputs[3][0, 3] += 5.0
    *_, second_wrist = apply_calibration_perturbation(
        "extrinsics_wrist_frozen", *moved_inputs, state=state
    )
    np.testing.assert_allclose(second_wrist, first_wrist)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown calibration perturbation"):
        perturbation_spec("random_unreported_noise")


def _assert_valid_se3(transform):
    np.testing.assert_allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(transform[:3, :3]), 1.0, atol=1e-6)


def test_identity_extrinsics_replace_both_camera_transforms():
    inputs = _calibration()
    *_, agent_t, wrist_t = apply_calibration_perturbation(
        "extrinsics_both_identity", *inputs, state=PerturbationState()
    )
    np.testing.assert_allclose(agent_t, np.eye(4))
    np.testing.assert_allclose(wrist_t, np.eye(4))


def test_random_episode_extrinsics_are_valid_fixed_and_reproducible():
    inputs = _calibration()
    state = PerturbationState(random_seed=123)
    *_, agent_first, wrist_first = apply_calibration_perturbation(
        "extrinsics_both_random_episode", *inputs, state=state
    )
    *_, agent_second, wrist_second = apply_calibration_perturbation(
        "extrinsics_both_random_episode", *inputs, state=state
    )
    np.testing.assert_allclose(agent_first, agent_second)
    np.testing.assert_allclose(wrist_first, wrist_second)
    replay_state = PerturbationState(random_seed=123)
    *_, replay_agent, replay_wrist = apply_calibration_perturbation(
        "extrinsics_both_random_episode", *inputs, state=replay_state
    )
    np.testing.assert_allclose(agent_first, replay_agent)
    np.testing.assert_allclose(wrist_first, replay_wrist)
    _assert_valid_se3(agent_first)
    _assert_valid_se3(wrist_first)


def test_random_query_extrinsics_are_valid_and_change_each_query():
    inputs = _calibration()
    state = PerturbationState(random_seed=456)
    *_, agent_first, wrist_first = apply_calibration_perturbation(
        "extrinsics_both_random_query", *inputs, state=state
    )
    *_, agent_second, wrist_second = apply_calibration_perturbation(
        "extrinsics_both_random_query", *inputs, state=state
    )
    assert not np.allclose(agent_first, agent_second)
    assert not np.allclose(wrist_first, wrist_second)
    for transform in (agent_first, wrist_first, agent_second, wrist_second):
        _assert_valid_se3(transform)


def _assert_valid_random_intrinsic(intrinsic):
    assert intrinsic.shape == (3, 3)
    assert np.isfinite(intrinsic).all()
    assert intrinsic[0, 0] > 0.0
    assert intrinsic[1, 1] > 0.0
    np.testing.assert_allclose(intrinsic[2], [0.0, 0.0, 1.0])
    assert abs(np.linalg.det(intrinsic)) > 1e-6


def test_random_episode_intrinsics_are_valid_fixed_and_reproducible():
    inputs = _calibration()
    state = PerturbationState(random_seed=789)
    first_agent, first_wrist, *_ = apply_calibration_perturbation(
        "intrinsics_both_random_episode", *inputs, state=state
    )
    second_agent, second_wrist, *_ = apply_calibration_perturbation(
        "intrinsics_both_random_episode", *inputs, state=state
    )
    np.testing.assert_allclose(first_agent, second_agent)
    np.testing.assert_allclose(first_wrist, second_wrist)

    replay_agent, replay_wrist, *_ = apply_calibration_perturbation(
        "intrinsics_both_random_episode", *inputs, state=PerturbationState(random_seed=789)
    )
    np.testing.assert_allclose(first_agent, replay_agent)
    np.testing.assert_allclose(first_wrist, replay_wrist)
    _assert_valid_random_intrinsic(first_agent)
    _assert_valid_random_intrinsic(first_wrist)


def test_random_query_intrinsics_change_and_leave_extrinsics_clean():
    inputs = _calibration()
    state = PerturbationState(random_seed=987)
    first_agent, first_wrist, first_agent_t, first_wrist_t = apply_calibration_perturbation(
        "intrinsics_both_random_query", *inputs, state=state
    )
    second_agent, second_wrist, second_agent_t, second_wrist_t = apply_calibration_perturbation(
        "intrinsics_both_random_query", *inputs, state=state
    )
    assert not np.allclose(first_agent, second_agent)
    assert not np.allclose(first_wrist, second_wrist)
    np.testing.assert_allclose(first_agent_t, inputs[2])
    np.testing.assert_allclose(first_wrist_t, inputs[3])
    np.testing.assert_allclose(second_agent_t, inputs[2])
    np.testing.assert_allclose(second_wrist_t, inputs[3])


@pytest.mark.parametrize(
    "mode",
    ["calibration_all_identity", "calibration_all_random_episode", "calibration_all_random_query"],
)
def test_joint_calibration_corruptions_change_both_k_and_t(mode):
    inputs = _calibration()
    agent_k, wrist_k, agent_t, wrist_t = apply_calibration_perturbation(
        mode, *inputs, state=PerturbationState(random_seed=2468)
    )
    assert not np.allclose(agent_k, inputs[0])
    assert not np.allclose(wrist_k, inputs[1])
    assert not np.allclose(wrist_t, inputs[3])
    if mode == "calibration_all_identity":
        np.testing.assert_allclose(agent_t, np.eye(4))
        np.testing.assert_allclose(wrist_t, np.eye(4))
    else:
        assert not np.allclose(agent_t, inputs[2])
    assert np.isfinite(agent_k).all()
    assert np.isfinite(wrist_k).all()
    assert np.isfinite(agent_t).all()
    assert np.isfinite(wrist_t).all()
