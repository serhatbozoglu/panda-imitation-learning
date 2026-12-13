"""Teleoperation tests, including a full task solved only by pressing keys."""

from __future__ import annotations

import glfw
import numpy as np
import pytest

from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.teleop.keyboard import KeyboardTeleop, TeleopConfig

FACING_ROBOT = 180.0


@pytest.fixture
def operator() -> KeyboardTeleop:
    return KeyboardTeleop(TeleopConfig.load())


def _settled(operator: KeyboardTeleop, azimuth: float = FACING_ROBOT) -> np.ndarray:
    for _ in range(30):
        action = operator.action(azimuth)
    return action


def test_directions_follow_the_camera(operator: KeyboardTeleop) -> None:
    speed = TeleopConfig.load().linear_speed
    operator.on_key(glfw.KEY_W, True)
    np.testing.assert_allclose(_settled(operator, 180.0)[:3], [-speed, 0, 0], atol=1e-3)
    np.testing.assert_allclose(_settled(operator, 0.0)[:3], [speed, 0, 0], atol=1e-3)
    operator.on_key(glfw.KEY_W, False)
    operator.on_key(glfw.KEY_D, True)
    np.testing.assert_allclose(_settled(operator, 180.0)[:3], [0, speed, 0], atol=1e-3)


def test_release_stops_and_diagonals_are_not_faster(operator: KeyboardTeleop) -> None:
    for key in (glfw.KEY_W, glfw.KEY_D, glfw.KEY_R):
        operator.on_key(key, True)
    assert np.linalg.norm(_settled(operator)[:3]) == pytest.approx(TeleopConfig.load().linear_speed, abs=1e-3)
    operator.release_all()
    np.testing.assert_array_equal(_settled(operator)[:6], 0.0)


def test_emergency_stop_is_immediate_and_keeps_the_grip(operator: KeyboardTeleop) -> None:
    operator.on_key(glfw.KEY_SPACE, True)
    operator.on_key(glfw.KEY_W, True)
    _settled(operator)
    operator.on_key(glfw.KEY_ESCAPE, True)
    np.testing.assert_array_equal(operator.action(FACING_ROBOT), [0, 0, 0, 0, 0, 0, 1])
    operator.on_key(glfw.KEY_SPACE, False)
    operator.on_key(glfw.KEY_SPACE, True)
    assert operator.gripper_closed  # gripper is locked while stopped
    operator.on_key(glfw.KEY_ENTER, True)
    assert np.any(operator.action(FACING_ROBOT)[:3] != 0)


@pytest.mark.sim
def test_an_object_can_be_put_in_the_box_with_keys_only(operator: KeyboardTeleop) -> None:
    """A stand-in operator that can only press keys, as a person would."""
    # Facing the robot (azimuth 180): W is -x, D is +y.
    axes = ((glfw.KEY_S, glfw.KEY_W), (glfw.KEY_D, glfw.KEY_A), (glfw.KEY_R, glfw.KEY_F))

    with TaskEnv(EnvConfig.load("bins")) as env:
        obs = env.reset(0)

        def steer(goal: np.ndarray, tolerance: float = 0.012, limit: int = 300) -> None:
            nonlocal obs
            for _ in range(limit):
                error = goal - obs["robot0_eef_pos"]
                operator.on_key(glfw.KEY_LEFT_SHIFT, bool(np.linalg.norm(error) < 0.05))
                for value, (positive, negative) in zip(error, axes, strict=True):
                    operator.on_key(positive, bool(value > tolerance / 2))
                    operator.on_key(negative, bool(value < -tolerance / 2))
                if np.linalg.norm(error) < tolerance:
                    break
                obs = env.step(operator.action(FACING_ROBOT)).obs
            else:
                pytest.fail(f"keys could not reach {goal}, stuck at {obs['robot0_eef_pos']}")
            operator.release_all()

        def toggle_gripper() -> None:
            nonlocal obs
            operator.on_key(glfw.KEY_SPACE, True)
            operator.on_key(glfw.KEY_SPACE, False)
            for _ in range(12):
                obs = env.step(operator.action(FACING_ROBOT)).obs

        can = obs["Can_pos"].copy()
        assert not any(env.placed.values())
        steer(can + [0, 0, 0.12])
        steer(can)
        toggle_gripper()
        steer(np.array([can[0], can[1], 1.02]))
        steer(np.array([0.14, 0.34, 1.02]), tolerance=0.03)
        steer(np.array([0.14, 0.34, 0.88]), tolerance=0.03)
        toggle_gripper()
        steer(np.array([0.14, 0.34, 1.0]), tolerance=0.03)
        assert env.placed == {"Milk": False, "Bread": False, "Cereal": False, "Can": True}
