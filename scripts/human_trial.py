"""Measure yourself on the robot's own test scenes (Human vs Machine).

Same scenes, same 20 s limit, one try each. The clock starts with your first
key. Nothing here is used for training. Closing the window keeps your place.

Usage: uv run python scripts/human_trial.py --episodes 20
"""

from __future__ import annotations

import argparse
import json

from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.paths import RESULTS_DIR
from panda_imitation_learning.seeds import episode_seeds
from panda_imitation_learning.teleop.keyboard import HELP_TEXT, KeyboardTeleop, TeleopConfig
from panda_imitation_learning.viz.window import SimWindow

PATH = RESULTS_DIR / "metrics" / "lift_test_human_operator.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    done = json.loads(PATH.read_text())["episodes"] if PATH.exists() else []
    config, operator = TeleopConfig.load(), KeyboardTeleop(TeleopConfig.load())
    with TaskEnv(EnvConfig.load("lift")) as env, SimWindow(env, title="PANDA IMITATION LEARNING - Human trial") as window:
        window.set_view(**config.cameras["lift"])
        window.on_key, window.on_focus_lost = operator.on_key, operator.release_all
        for seed in episode_seeds("test", args.episodes)[len(done) :]:
            env.reset(seed)
            operator.reset()
            operator.release_all()
            window.snap()
            steps, collisions, linger, result = 0, 0, env.config.control_freq, None
            while linger > 0 and not window.should_close:
                ended = result is not None and (result.solved or result.timeout)
                if ended:
                    linger -= 1
                elif steps or operator.engaged:
                    result = env.step(operator.action(window.camera.azimuth))
                    steps += 1
                    collisions += result.collision
                state = "Move to start" if not steps else f"{steps / env.config.control_freq:.1f} s"
                if ended:
                    state = "SUCCESS" if result.solved else "TIME IS UP"
                header = f"PANDA IMITATION LEARNING\nHuman trial\nScene {len(done) + 1} / {args.episodes}\n{state}"
                window.show(header, HELP_TEXT if operator.show_help else "")
            if result is None or not (result.solved or result.timeout):
                break  # closed midway: this scene is offered again next time
            duration = steps / env.config.control_freq
            done.append({"seed": seed, "solved": result.solved, "duration_s": duration, "collision_steps": collisions})
            PATH.parent.mkdir(parents=True, exist_ok=True)
            PATH.write_text(json.dumps({"controller": "human_operator", "episodes": done}, indent=1))
    print(f"{sum(e['solved'] for e in done)}/{len(done)} solved; saved {PATH}")


if __name__ == "__main__":
    main()
