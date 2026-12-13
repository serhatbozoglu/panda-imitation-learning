"""Shared control: taking over, handing back, and learning only from the person."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import glfw
import numpy as np
import pytest

from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.data.store import DemoStore
from panda_imitation_learning.data.validate import validate_episode
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.teleop.correction import Control, CorrectionSession
from panda_imitation_learning.teleop.keyboard import KeyboardTeleop, TeleopConfig


@pytest.mark.sim
def test_takeover_is_recorded_and_segments_hold_only_human_steps(tmp_path: Path) -> None:
    with TaskEnv(EnvConfig.load("lift", object_spread=0.22, horizon=300)) as env:
        operator = KeyboardTeleop(TeleopConfig.load())
        policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale)
        store = DemoStore.create_or_open(tmp_path / "fix.hdf5", "correction", env)
        session = CorrectionSession(env, store, operator, policy)

        def run(steps: int) -> None:
            for _ in range(steps):
                session.tick(180.0)

        run(10)
        session.on_key(glfw.KEY_ENTER, True)  # a failing robot cannot be skipped
        session.on_key(glfw.KEY_BACKSPACE, True)
        run(1)
        assert session.control is Control.ROBOT and not session.intervened and session.skip_refused
        session.on_key(glfw.KEY_R, True)
        run(12)
        assert session.control is Control.HUMAN
        session.on_key(glfw.KEY_TAB, True)
        while session.control is Control.ROBOT:
            run(1)
        assert session.episode is not None and session.episode.success
        session.on_key(glfw.KEY_Y, True)

        saved = store.read("demo_0")
        np.testing.assert_array_equal(np.flatnonzero(saved.interventions), np.arange(11, 23))
        (segment,) = saved.human_segments()
        np.testing.assert_array_equal(segment.actions, saved.actions[11:23])
        assert saved.human_segments(min_steps=13) == []
        assert validate_episode(saved, env) == []

        while session.control is Control.ROBOT:  # robot manages alone: nothing to keep
            run(1)
        session.on_key(glfw.KEY_Y, True)
        assert session.kept == 1 and session.alone == 1 and len(store.names()) == 1


@pytest.mark.sim
def test_spread_moves_the_cube_and_old_files_stay_compatible(tmp_path: Path) -> None:
    with TaskEnv(EnvConfig.load("lift", object_spread=0.22)) as env:
        positions = np.array([env.reset(seed)["object_pos"][:2] for seed in range(20)])
    assert 0.1 < np.abs(positions).max() <= 0.221
    with pytest.raises(ValueError, match="only supported"):
        TaskEnv(replace(EnvConfig.load("pick_place"), object_spread=0.1))
