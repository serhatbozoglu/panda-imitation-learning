"""Control the Panda yourself: pick up the objects and put them in the box.

Nothing is recorded; this is free practice.

Usage: uv run python scripts/teleop.py [--task bins|pick_place|lift] [--seed 0]
"""

from __future__ import annotations

import argparse

from panda_imitation_learning.envs import EnvConfig, StepResult, TaskEnv
from panda_imitation_learning.teleop.keyboard import HELP_TEXT, KeyboardTeleop, TeleopConfig
from panda_imitation_learning.viz.window import SimWindow


def status_text(env: TaskEnv, operator: KeyboardTeleop, result: StepResult | None) -> str:
    """Compose the on-screen status."""
    lines = ["PANDA IMITATION LEARNING", "Human control", f"Time {env.sim_time:.0f} s"]
    lines.append("Gripper CLOSED" if operator.gripper_closed else "Gripper open")
    placed = env.placed
    if placed:
        lines.append(f"In the box: {sum(placed.values())} / {len(placed)}")
        lines += [f"  [{'x' if done else ' '}] {name}" for name, done in placed.items()]
    if operator.stopped:
        lines.append("EMERGENCY STOP - Enter to resume")
    elif result is not None and result.solved:
        lines.append("TASK COMPLETE - Backspace for a new scene")
    elif result is not None and result.limited:
        lines.append("Near the edge - slowing down")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="bins", choices=["bins", "pick_place", "lift"])
    parser.add_argument("--seed", type=int, default=0, help="first scene; each reset moves to the next one")
    args = parser.parse_args()

    config = TeleopConfig.load()
    operator = KeyboardTeleop(config)
    with TaskEnv(EnvConfig.load(args.task)) as env, SimWindow(env, title="PANDA IMITATION LEARNING - Teleoperation") as window:
        window.set_view(**config.cameras[args.task])
        window.on_key = operator.on_key
        window.on_focus_lost = operator.release_all
        seed = args.seed
        env.reset(seed)
        window.snap()
        result: StepResult | None = None
        while not window.should_close:
            if operator.reset_requested:
                seed += 1
                env.reset(seed)
                operator.reset()
                window.snap()
                result = None
            result = env.step(operator.action(window.camera.azimuth))
            window.show(status_text(env, operator, result), HELP_TEXT if operator.show_help else "")


if __name__ == "__main__":
    main()
