"""Let the robot try on its own, in a live window, with what it has learned.

Usage:
    uv run python scripts/autonomous.py --task lift --untrained   # before the first lesson
    uv run python scripts/autonomous.py --task lift               # most recently trained policy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.models.bc import BCPolicy, load_policy
from panda_imitation_learning.paths import REPO_ROOT
from panda_imitation_learning.seeds import episode_seeds
from panda_imitation_learning.teleop.keyboard import TeleopConfig
from panda_imitation_learning.training.bc import TrainConfig
from panda_imitation_learning.viz.window import SimWindow


def latest_checkpoint(task: str) -> Path:
    found = sorted((REPO_ROOT / "checkpoints" / task).glob("*/policy.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        sys.exit(f"nothing trained yet; run: uv run python scripts/train.py --task {task}")
    return found[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", action="store_true", help="show the explanatory text in the picture")
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--untrained", action="store_true", help="random network: no lessons at all")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--spread", type=float, help="Lift: cube area in metres from the centre (lessons: 0.03)")
    parser.add_argument("--video", type=Path, help="also save an MP4 here")
    args = parser.parse_args()
    if args.video and args.video.exists():
        sys.exit(f"{args.video} already exists")

    with TaskEnv(EnvConfig.load(args.task, object_spread=args.spread)) as env:
        seeds = episode_seeds("validation", args.episodes)
        if args.untrained:
            policy = BCPolicy.untrained(args.task, env.reset(seeds[0]), TrainConfig.load().hidden_sizes)
            learned = "No lessons yet"
        else:
            policy = load_policy(args.checkpoint or latest_checkpoint(args.task))
            if policy.info.task != args.task:
                sys.exit(f"this policy learned {policy.info.task}, not {args.task}")
            learned = f"Learned from {policy.info.demos} {policy.info.source} demonstration(s)"
            if policy.info.corrections:
                learned += f" + {policy.info.corrections} corrections"
        print(learned)
        successes = 0
        with SimWindow(env, title="PANDA IMITATION LEARNING - Autonomous", video_path=args.video, labels=args.labels) as window:
            cameras = TeleopConfig.load().cameras
            window.set_view(**cameras.get(f"{args.task}_wide", cameras[args.task]))
            for number, seed in enumerate(seeds, start=1):
                obs = env.reset(seed)
                policy.reset()
                window.snap()
                linger, ended, solved = env.config.control_freq, False, False
                while linger > 0 and not window.should_close:
                    if not ended:
                        result = env.step(policy.act(obs))
                        obs = result.obs
                        solved = result.solved
                        ended = solved or result.timeout
                        successes += solved
                    else:
                        linger -= 1
                    state = ("SUCCESS" if solved else "FAILED - time is up") if ended else "Robot decides alone"
                    window.show(
                        f"PANDA IMITATION LEARNING\nAutonomous\n{learned}\nAttempt {number} / {len(seeds)}\n"
                        f"Successes: {successes}\n{state}"
                    )
                if window.should_close:
                    break
                print(f"attempt {number}: {'success' if solved else 'failed'}")


if __name__ == "__main__":
    main()
