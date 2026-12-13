"""Recording, storage, replay validation and behavior cloning.

Demonstrations here come from the scripted controller and are labelled so.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import glfw
import numpy as np
import pytest

from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.data.episode import Episode, EpisodeRecorder
from panda_imitation_learning.data.store import DemoStore
from panda_imitation_learning.data.validate import validate_episode
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.models.bc import CheckpointInfo, FEATURES, load_policy, save_checkpoint
from panda_imitation_learning.teleop.keyboard import KeyboardTeleop, TeleopConfig
from panda_imitation_learning.teleop.lesson import Lesson, Stage, read_attempts
from panda_imitation_learning.training.bc import TrainConfig, active_steps, split_episodes, to_arrays, train


def scripted_episode(env: TaskEnv, seed: int) -> Episode:
    policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale)
    obs = env.reset(seed)
    recorder = EpisodeRecorder(env)
    while True:
        result = recorder.step(obs, policy.act(obs))
        obs = result.obs
        if result.solved or result.timeout:
            return recorder.finish("solved" if result.solved else "timeout")


@pytest.fixture(scope="module")
def env():
    with TaskEnv(EnvConfig.load("lift")) as environment:
        yield environment


@pytest.fixture(scope="module")
def episodes(env: TaskEnv) -> list[Episode]:
    return [scripted_episode(env, seed) for seed in range(3)]


@pytest.mark.sim
def test_stored_episode_is_identical_and_replays(env: TaskEnv, episodes: list[Episode], tmp_path: Path) -> None:
    store = DemoStore.create_or_open(tmp_path / "lift.hdf5", "scripted", env)
    assert [store.append(e) for e in episodes[:2]] == ["demo_0", "demo_1"]
    loaded = store.read("demo_1")
    np.testing.assert_array_equal(loaded.actions, episodes[1].actions)
    np.testing.assert_array_equal(loaded.obs["object_pos"], episodes[1].obs["object_pos"])
    assert validate_episode(loaded, env) == []
    assert store.source == "scripted" and store.env_config == env.config


@pytest.mark.sim
def test_sources_and_environments_never_mix(env: TaskEnv, tmp_path: Path) -> None:
    path = tmp_path / "lift.hdf5"
    DemoStore.create_or_open(path, "scripted", env)
    with pytest.raises(ValueError, match="source"):
        DemoStore.create_or_open(path, "human", env)


@pytest.mark.sim
def test_validator_rejects_damaged_episodes(env: TaskEnv, episodes: list[Episode]) -> None:
    good = episodes[0]
    shifted = replace(good, actions=np.roll(good.actions, 1, axis=0))
    assert validate_episode(shifted, env)  # observation/action misalignment
    assert validate_episode(replace(good, seed=1), env)
    assert "reserved" in validate_episode(replace(good, seed=100_000), env)[0]
    assert validate_episode(replace(good, success=False), env)


@pytest.mark.sim
def test_lesson_records_only_what_the_operator_keeps(env: TaskEnv, tmp_path: Path) -> None:
    store = DemoStore.create_or_open(tmp_path / "lift.hdf5", "scripted", env)
    operator = KeyboardTeleop(TeleopConfig.load())
    lesson = Lesson(env, store, operator)

    def press(key: int) -> None:
        lesson.on_key(key, True)
        lesson.on_key(key, False)

    def attempt() -> None:
        before = env.state
        for _ in range(5):
            lesson.tick(180.0)
        np.testing.assert_array_equal(env.state, before)  # frozen until the first key
        assert lesson.stage is Stage.READY
        lesson.on_key(glfw.KEY_F, True)
        for _ in range(10):
            lesson.tick(180.0)
        assert lesson.stage is Stage.RECORDING
        press(glfw.KEY_ENTER)
        assert lesson.stage is Stage.REVIEW

    attempt()
    press(glfw.KEY_N)
    assert store.names() == []
    attempt()
    press(glfw.KEY_Y)
    assert store.names() == ["demo_0"] and lesson.kept == 1
    saved = store.read("demo_0")
    assert not saved.success and saved.end_reason == "finished" and len(saved) == 10

    lesson.tick(180.0)
    lesson.on_key(glfw.KEY_F, True)
    lesson.tick(180.0)
    press(glfw.KEY_ESCAPE)
    lesson.tick(180.0)
    assert lesson.stage is Stage.REVIEW and lesson.episode.end_reason == "emergency_stop"
    press(glfw.KEY_N)
    log = read_attempts(tmp_path / "lift.attempts.jsonl")
    assert [entry["seed"] for entry in log] == [0, 1, 2]
    assert [entry["kept"] for entry in log] == [False, True, False]
    assert validate_episode(saved, env) == []  # last: it resets the shared environment


@pytest.mark.sim
def test_action_sequences_follow_the_demonstration(episodes: list[Episode]) -> None:
    config = replace(TrainConfig.load(), drop_idle=False)
    _, targets = to_arrays(episodes[:1], config)
    actions = episodes[0].actions
    assert targets.shape == (len(actions), config.chunk_size, 7)
    np.testing.assert_allclose(targets[5], actions[5 : 5 + config.chunk_size], atol=1e-6)
    np.testing.assert_allclose(targets[-1], np.repeat(actions[-1:], config.chunk_size, axis=0), atol=1e-6)


@pytest.mark.sim
def test_relative_features_ignore_where_the_scene_is(episodes: list[Episode]) -> None:
    obs = episodes[0].obs
    moved = {**obs}
    for key in ("robot0_eef_pos", "object_pos"):
        moved[key] = obs[key] + [0.1, -0.05, 0.0]
    np.testing.assert_allclose(FEATURES["relative"](moved), FEATURES["relative"](obs), atol=1e-5)


def test_split_is_by_episode_and_disjoint() -> None:
    assert split_episodes(1, 0.2, 0) == ([0], [])
    chosen, held_out = split_episodes(10, 0.2, 0)
    assert len(held_out) == 2 and sorted(chosen + held_out) == list(range(10))
    assert split_episodes(10, 0.2, 0) == (chosen, held_out)


def test_pauses_are_dropped_but_gripper_changes_are_kept() -> None:
    actions = np.zeros((40, 7))
    actions[:, 6] = -1.0
    actions[:5, 0] = 0.5  # move, pause, close, pause
    actions[20:, 6] = 1.0
    kept = np.flatnonzero(active_steps(actions, settle=4))
    np.testing.assert_array_equal(kept, [0, 1, 2, 3, 4, 20, 21, 22, 23])


@pytest.mark.sim
def test_training_reduces_error_and_checkpoint_restores_the_policy(
    env: TaskEnv, episodes: list[Episode], tmp_path: Path
) -> None:
    config = replace(TrainConfig.load(), steps=300)
    result = train(episodes, config)
    assert result.history[-1].train_loss < 0.2 * result.history[0].train_loss
    assert not set(result.train_episodes) & set(result.validation_episodes)

    # Normalisation must come from training episodes only.
    kept = [FEATURES[config.features](episodes[i].obs)[active_steps(episodes[i].actions)] for i in result.train_episodes]
    np.testing.assert_allclose(result.network.mean.cpu().numpy(), np.concatenate(kept).mean(0), atol=1e-4)

    info = CheckpointInfo(
        "lift", "scripted", 3, 2, config.steps, 0, config.method, config.features, config.execute_steps
    )
    save_checkpoint(tmp_path / "policy.pt", result.network, info, config.hidden_sizes)
    policy = load_policy(tmp_path / "policy.pt")
    action = policy.act(env.reset(0))
    assert policy.info == info and action.shape == (7,) and np.all(np.abs(action) <= 1.0)
