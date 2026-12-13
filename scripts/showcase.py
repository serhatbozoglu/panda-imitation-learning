"""Show the Panda working in a live window; optionally save an MP4.

The robot is driven by the classical programmed controller, NOT by a learned
policy. The on-screen label says so; keep it visible in published footage.

Usage:
    uv run python scripts/showcase.py --task pick_place --episodes 3
    uv run python scripts/showcase.py --idle      # motionless, waiting for a command
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.paths import RESULTS_DIR
from panda_imitation_learning.seeds import episode_seeds
from panda_imitation_learning.viz.window import SimWindow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", action="store_true", help="show the explanatory text in the picture")
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--episodes", type=int, default=3, help="0 = run until the window is closed")
    parser.add_argument("--orbit", type=float, default=4.0, help="camera orbit speed, degrees per second")
    parser.add_argument("--idle", action="store_true", help="show the motionless robot in its initial pose")
    parser.add_argument("--record", action="store_true", help="save an MP4 under results/videos/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    video = None
    if args.record:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video = RESULTS_DIR / "videos" / f"scripted_{args.task}_{stamp}.mp4"

    with TaskEnv(EnvConfig.load(args.task)) as env, SimWindow(env, video_path=video, labels=args.labels) as window:
        if args.idle:
            env.reset(episode_seeds("demo", 1)[0])
            window.snap()
            while not window.should_close:  # physics is paused, so nothing can drift
                window.show("PANDA IMITATION LEARNING\nWaiting for command")
            return

        policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale, align_yaw=args.task == "lift")
        seeds = episode_seeds("demo", args.episodes or 10_000)
        for number, seed in enumerate(seeds, start=1):
            obs = env.reset(seed)
            policy.reset()
            window.snap()
            linger = env.config.control_freq  # keep showing the result for one second
            solved = False
            while linger > 0 and not window.should_close:
                result = env.step(policy.act(obs))
                obs = result.obs
                solved |= result.solved
                if solved or result.timeout:
                    linger -= 1
                if not window.camera_moved:  # the mouse takes over from the automatic orbit
                    window.camera.azimuth += args.orbit / env.config.control_freq
                state = "SUCCESS" if solved else policy.phase.name
                window.show(f"PANDA IMITATION LEARNING\nProgrammed control\nEpisode {number}\n{state}")
            logging.info("episode %d (seed %d): %s", number, seed, "success" if solved else "not solved")
            if window.should_close:
                break


if __name__ == "__main__":
    main()
