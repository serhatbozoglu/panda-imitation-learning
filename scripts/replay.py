"""Play a recorded demonstration back by re-executing its actions.

This is a recording, not a decision made by the robot; the label says so.

Usage: uv run python scripts/replay.py --task lift [--demo demo_0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from panda_imitation_learning.data.store import SOURCE_DIRS, DemoStore, dataset_path
from panda_imitation_learning.envs import TaskEnv
from panda_imitation_learning.teleop.keyboard import TeleopConfig
from panda_imitation_learning.viz.window import SimWindow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", action="store_true", help="show the explanatory text in the picture")
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--source", default="human", choices=list(SOURCE_DIRS))
    parser.add_argument("--data", type=Path, help="demonstration file (default: the task's own)")
    parser.add_argument("--first", type=int, help="only the first N")
    parser.add_argument("--video", type=Path, help="also save an MP4 here")
    parser.add_argument("--demo", help="default: all of them")
    args = parser.parse_args()
    path = args.data or dataset_path(args.task, args.source)
    if args.video and args.video.exists():
        sys.exit(f"{args.video} already exists")
    if not path.exists():
        sys.exit(f"no demonstrations yet: {path}")

    store = DemoStore(path)
    with TaskEnv(store.env_config) as env, SimWindow(env, title="PANDA IMITATION LEARNING - Replay", video_path=args.video, labels=args.labels) as window:
        window.set_view(**TeleopConfig.load().cameras[args.task])
        for name in [args.demo] if args.demo else store.names()[: args.first]:
            episode = store.read(name)
            env.reset(episode.seed)
            window.snap()
            hold = [None] * env.config.control_freq  # freeze on the last frame for a second
            who = "HUMAN"
            for step, action in enumerate([*episode.actions, *hold]):
                if window.should_close:
                    return
                if action is not None:
                    env.step(action)
                    who = "HUMAN" if episode.interventions[step] else "ROBOT"
                window.show(f"PANDA IMITATION LEARNING\nReplay of a recorded demonstration\n{store.source} {name}\n{who} in control")


if __name__ == "__main__":
    main()
