"""Phase 1 tests: seeding, safety limits, cameras, scripted control."""

from __future__ import annotations

import numpy as np
import pytest

from panda_imitation_learning.control.safety import Workspace
from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.evaluation.rollout import evaluate, wilson_interval
from panda_imitation_learning.seeds import SEED_RANGES, episode_seeds

TASKS = ("lift", "pick_place")


def _rollout(env: TaskEnv, seed: int, steps: int = 60) -> np.ndarray:
    env.reset(seed)
    actions = np.random.default_rng(7).uniform(-0.5, 0.5, size=(steps, env.action_dim))
    states = [env.state]
    for action in actions:
        env.step(action)
        states.append(env.state)
    return np.array(states)


@pytest.mark.sim
@pytest.mark.parametrize("task", TASKS)
def test_episode_is_reproducible_from_seed_and_actions(task: str) -> None:
    with TaskEnv(EnvConfig.load(task)) as env:
        first = _rollout(env, seed=3)
        _rollout(env, seed=4)  # an episode in between must leave no trace
        again = _rollout(env, seed=3)
    with TaskEnv(EnvConfig.load(task)) as fresh:
        elsewhere = _rollout(fresh, seed=3)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, elsewhere)


@pytest.mark.sim
def test_seeds_change_the_scene_but_not_the_physics_or_global_rng() -> None:
    with TaskEnv(EnvConfig.load("lift")) as env:
        np.random.seed(0)
        expected = np.random.random()
        np.random.seed(0)
        a = env.reset(1)["object_pos"].copy()
        physics = env.model_hash
        b = env.reset(2)["object_pos"].copy()
        assert np.random.random() == expected
        assert not np.allclose(a[:2], b[:2])
        assert env.model_hash == physics


@pytest.mark.sim
def test_recorded_state_can_be_shown_again() -> None:
    with TaskEnv(EnvConfig.load("lift")) as env:
        states = _rollout(env, seed=5)
        env.reset(6)
        env.set_state(states[-1])
        np.testing.assert_allclose(env.state, states[-1])


@pytest.mark.sim
def test_cameras_return_upright_uint8_images() -> None:
    cameras = ("agentview", "robot0_eye_in_hand")
    with TaskEnv(EnvConfig.load("lift", cameras=cameras, camera_size=84)) as env:
        obs = env.reset(0)
        for camera in cameras:
            image = obs[f"{camera}_image"]
            assert image.shape == (84, 84, 3) and image.dtype == np.uint8
            assert image.std() > 5  # not blank


@pytest.mark.sim
def test_workspace_holds_under_a_constant_push() -> None:
    with TaskEnv(EnvConfig.load("lift")) as env:
        env.reset(0)
        push = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        results = [env.step(push) for _ in range(80)]
        assert results[-1].limited
        assert results[-1].obs["robot0_eef_pos"][1] < env.workspace.high[1] + 0.02


@pytest.mark.sim
@pytest.mark.parametrize("task", TASKS)
def test_scripted_controller_solves_the_task(task: str) -> None:
    with TaskEnv(EnvConfig.load(task)) as env:
        policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale, align_yaw=task == "lift")
        outcomes = evaluate(env, policy, episode_seeds("demo", 5))
    assert all(o.solved for o in outcomes), outcomes


def test_workspace_limit() -> None:
    box = Workspace([-1, -1, 0], [1, 1, 1])
    inside, changed = box.limit(np.full(7, 0.5), np.array([0.0, 0.0, 0.5]), 0.05)
    assert not changed
    np.testing.assert_allclose(inside, 0.5)
    stopped, changed = box.limit(np.ones(7), np.array([1.0, 0.0, 0.5]), 0.05)
    assert changed and stopped[0] == 0.0 and stopped[6] == 1.0
    back, _ = box.limit(-np.ones(7), np.array([1.5, 0.0, 0.5]), 0.05)
    assert back[0] == -1.0  # outside the box: moving back is allowed
    with pytest.raises(ValueError):
        box.limit(np.full(7, np.nan), np.zeros(3), 0.05)


def test_seed_ranges_are_disjoint() -> None:
    seen: set[int] = set()
    for seeds in SEED_RANGES.values():
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
    with pytest.raises(ValueError):
        episode_seeds("demo", 10, offset=99_995)


def test_wilson_interval() -> None:
    low, high = wilson_interval(50, 50)
    assert 0.92 < low < 0.94 and high == pytest.approx(1.0)
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0) and 0.2 < high < 0.35
