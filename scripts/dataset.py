"""Summarise and validate recorded demonstrations.

Usage: uv run python scripts/dataset.py --task lift
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from panda_imitation_learning.data.store import SOURCE_DIRS, DemoStore, dataset_path
from panda_imitation_learning.data.validate import validate_episode
from panda_imitation_learning.envs import TaskEnv
from panda_imitation_learning.teleop.lesson import read_attempts
from panda_imitation_learning.training.bc import active_steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="lift")
    parser.add_argument("--source", default="human", choices=list(SOURCE_DIRS))
    args = parser.parse_args()
    path = dataset_path(args.task, args.source)
    if not path.exists():
        sys.exit(f"no demonstrations yet: {path}")

    store = DemoStore(path)
    print(f"{path}\nsource: {store.source}")
    invalid, seconds = 0, []
    with TaskEnv(store.env_config) as env:
        if env.model_hash != store.model_hash:
            sys.exit("the simulation model changed since recording; replay would be meaningless")
        for name in store.names():
            episode = store.read(name)
            problems = validate_episode(episode, env)
            invalid += bool(problems)
            seconds.append(len(episode) / env.config.control_freq)
            idle = 1.0 - active_steps(episode.actions).mean()
            outcome = "solved" if episode.success else f"not solved ({episode.end_reason})"
            print(
                f"  {name:8s} seed={episode.seed:<4d} {seconds[-1]:5.1f} s  idle {idle:4.0%}  {outcome:12s} "
                f"{'REPLAY OK' if not problems else 'INVALID: ' + '; '.join(problems)}"
            )
    if seconds:
        print(f"{len(seconds)} demonstrations, mean {np.mean(seconds):.1f} s, invalid: {invalid}")
    attempts = read_attempts(path.with_suffix(".attempts.jsonl"))
    if attempts:
        total = sum(float(a["total_s"]) for a in attempts)
        print(f"{len(attempts)} attempts, {sum(bool(a['kept']) for a in attempts)} kept, human time {total / 60:.1f} min")
    if invalid:
        sys.exit(1)


if __name__ == "__main__":
    main()
