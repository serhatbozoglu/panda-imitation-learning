"""Checks that a recorded demonstration is well formed and physically replayable."""

from __future__ import annotations

import numpy as np

from panda_imitation_learning.data.episode import Episode
from panda_imitation_learning.envs.task_env import TaskEnv
from panda_imitation_learning.seeds import DEMO_SEEDS

REPLAY_TOLERANCE = 1e-6


def validate_episode(episode: Episode, env: TaskEnv) -> list[str]:
    """Return every problem found; an empty list means the episode is sound.

    The decisive check re-executes the recorded actions from the episode's
    seed. Reaching the same states proves actions, observations and initial
    condition belong together.
    """
    problems = []
    steps = len(episode)
    if episode.seed not in DEMO_SEEDS:
        problems.append(f"seed {episode.seed} is reserved for evaluation")
    if any(len(values) != steps for values in episode.obs.values()) or len(episode.states) != steps + 1:
        return [*problems, "observation, action and state lengths disagree"]
    arrays = [episode.actions, episode.states, *episode.obs.values()]
    if not all(np.all(np.isfinite(a)) for a in arrays):
        return [*problems, "contains non-finite values"]
    if np.any(np.abs(episode.actions) > 1.0):
        problems.append("actions outside [-1, 1]")
    if not np.allclose(np.diff(episode.states[:, 0]), 1.0 / env.config.control_freq, atol=1e-6):
        problems.append("simulation time is not evenly spaced")

    obs = env.reset(episode.seed)
    if not np.allclose(env.state, episode.states[0], atol=REPLAY_TOLERANCE):
        return [*problems, "seed does not reproduce the initial state"]
    result = None
    for t, action in enumerate(episode.actions):
        if any(not np.allclose(obs[k], v[t], atol=REPLAY_TOLERANCE) for k, v in episode.obs.items()):
            return [*problems, f"observation differs on replay at step {t}"]
        result = env.step(action)
        obs = result.obs
        if not np.allclose(env.state, episode.states[t + 1], atol=REPLAY_TOLERANCE):
            return [*problems, f"state differs on replay at step {t}"]
    if result is not None and result.solved != episode.success:
        problems.append("success label does not match the replay")
    return problems
