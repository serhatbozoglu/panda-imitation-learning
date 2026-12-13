"""Run a policy on seeded episodes and summarise the outcome."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from panda_imitation_learning.control.policy import Policy
from panda_imitation_learning.envs.task_env import TaskEnv


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of one autonomous episode."""

    seed: int
    solved: bool
    steps: int
    duration_s: float  # simulated time, not wall-clock or human time
    collision_steps: int
    limited_steps: int
    failure_reason: str | None


def run_episode(env: TaskEnv, policy: Policy, seed: int) -> EpisodeOutcome:
    """Run until the task is solved or the horizon is reached."""
    obs = env.reset(seed)
    policy.reset()
    steps = collisions = limited = 0
    ever_success = False
    while True:
        result = env.step(policy.act(obs))
        obs = result.obs
        steps += 1
        collisions += result.collision
        limited += result.limited
        ever_success |= result.success
        if result.solved or result.timeout:
            break
    reason = None if result.solved else ("success_not_held" if ever_success else "timeout")
    return EpisodeOutcome(seed, result.solved, steps, steps / env.config.control_freq, collisions, limited, reason)


def evaluate(env: TaskEnv, policy: Policy, seeds: Iterable[int]) -> list[EpisodeOutcome]:
    return [run_episode(env, policy, seed) for seed in seeds]


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval; stays meaningful near 0% and 100%."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)
