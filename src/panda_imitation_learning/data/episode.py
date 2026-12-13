"""One recorded demonstration and the recorder that builds it."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from panda_imitation_learning.envs.task_env import Observation, StepResult, TaskEnv


@dataclass(frozen=True)
class Episode:
    """T control steps. ``obs[k][t]`` is what was seen *before* ``actions[t]``."""

    seed: int
    obs: dict[str, np.ndarray]
    actions: np.ndarray  # (T, 7), as executed after safety limits
    rewards: np.ndarray
    successes: np.ndarray
    limited: np.ndarray
    collisions: np.ndarray
    states: np.ndarray  # (T + 1, n): includes the final state
    interventions: np.ndarray  # True where a person was in control
    wall_times: np.ndarray  # seconds since the first step
    success: bool
    end_reason: str  # solved, finished, timeout or emergency_stop

    def __len__(self) -> int:
        return len(self.actions)

    def human_segments(self, min_steps: int = 5) -> list[Episode]:
        """Cut out the stretches a person controlled, dropping the robot's own actions.

        Segments start mid-episode, so they are for training only, not replay.
        """
        edges = np.flatnonzero(np.diff(self.interventions.astype(int), prepend=0, append=0))
        segments = []
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            if stop - start < min_steps:
                continue
            part = slice(start, stop)
            names = ("actions", "rewards", "successes", "limited", "collisions", "interventions", "wall_times")
            fields = {name: getattr(self, name)[part] for name in names}
            obs = {key: values[part] for key, values in self.obs.items()}
            segments.append(replace(self, obs=obs, states=self.states[start : stop + 1], **fields))
        return segments


class EpisodeRecorder:
    """Collects one episode, starting from the environment's current reset state."""

    def __init__(self, env: TaskEnv) -> None:
        if env.seed is None:
            raise RuntimeError("reset the environment before recording")
        self._env = env
        self._seed = env.seed
        self._obs: list[Observation] = []
        self._results: list[StepResult] = []
        self._states = [env.state]
        self._human: list[bool] = []
        self._wall: list[float] = []
        self._started = time.perf_counter()

    def __len__(self) -> int:
        return len(self._results)

    def step(self, obs: Observation, action: np.ndarray, human: bool = True) -> StepResult:
        """Execute ``action``, chosen while seeing ``obs``, and record both."""
        self._wall.append(time.perf_counter() - self._started)
        result = self._env.step(action)
        self._obs.append(obs)
        self._human.append(human)
        self._results.append(result)
        self._states.append(self._env.state)
        return result

    def finish(self, end_reason: str) -> Episode:
        if not self._results:
            raise ValueError("nothing was recorded")
        results = self._results
        return Episode(
            seed=self._seed,
            obs={key: np.stack([o[key] for o in self._obs]) for key in self._obs[0]},
            actions=np.stack([r.action for r in results]),
            rewards=np.array([r.reward for r in results]),
            successes=np.array([r.success for r in results]),
            limited=np.array([r.limited for r in results]),
            collisions=np.array([r.collision for r in results]),
            states=np.stack(self._states),
            interventions=np.array(self._human),
            wall_times=np.array(self._wall),
            success=results[-1].solved,
            end_reason=end_reason,
        )
