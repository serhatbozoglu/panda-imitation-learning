"""Create demonstrations with the programmed controller (NOT human data).

They go to datasets/scripted/ and every file, checkpoint and label derived
from them says "scripted".

Usage: uv run python scripts/record_scripted.py --task lift --demos 50
"""

from __future__ import annotations

import argparse
import sys

from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.data.episode import EpisodeRecorder
from panda_imitation_learning.data.store import DemoStore, dataset_path
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.seeds import episode_seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--demos", type=int, default=50)
    args = parser.parse_args()
    path = dataset_path(args.task, "scripted")
    if path.exists():
        sys.exit(f"{path} already exists")

    with TaskEnv(EnvConfig.load(args.task)) as env:
        store = DemoStore.create_or_open(path, "scripted", env)
        policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale, align_yaw=args.task == "lift")
        for seed in episode_seeds("demo", args.demos):
            obs = env.reset(seed)
            policy.reset()
            recorder = EpisodeRecorder(env)
            while True:
                result = recorder.step(obs, policy.act(obs), human=False)
                obs = result.obs
                if result.solved or result.timeout:
                    break
            store.append(recorder.finish("solved" if result.solved else "timeout"))
    print(f"{len(store.names())} scripted demonstrations in {path}")


if __name__ == "__main__":
    main()
