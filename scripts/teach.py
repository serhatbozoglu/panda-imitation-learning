"""Give the robot a lesson: record your own demonstrations.

The scene stays frozen until you press a movement key; recording starts then
and stops by itself when the task is solved. Afterwards press Y to keep the
demonstration or N to discard it.

Usage: uv run python scripts/teach.py --task lift
"""

from __future__ import annotations

import argparse

from panda_imitation_learning.data.store import DemoStore, dataset_path
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.teleop.keyboard import HELP_TEXT, KeyboardTeleop, TeleopConfig
from panda_imitation_learning.teleop.lesson import Lesson, Stage
from panda_imitation_learning.viz.window import SimWindow

TEACH_HELP = HELP_TEXT + "\nEnter   end this attempt"


def status_text(lesson: Lesson, operator: KeyboardTeleop, control_freq: int) -> str:
    lines = ["PANDA IMITATION LEARNING", "Human demonstration", f"Saved lessons: {lesson.kept}"]
    if lesson.stage is Stage.READY:
        lines += [lesson.message, "READY - move to start recording"]
    elif lesson.stage is Stage.RECORDING:
        lines += ["Gripper CLOSED" if operator.gripper_closed else "Gripper open", "REC"]
        if lesson.result is not None and lesson.result.limited:
            lines.append("Near the edge - slowing down")
    elif lesson.episode is not None:
        outcome = "TASK SOLVED" if lesson.episode.success else f"NOT SOLVED ({lesson.episode.end_reason})"
        lines += [f"{outcome}  {len(lesson.episode) / control_freq:.1f} s", "Y  keep     N  discard"]
    return "\n".join(line for line in lines if line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    args = parser.parse_args()

    config = TeleopConfig.load()
    operator = KeyboardTeleop(config)
    path = dataset_path(args.task, "human")
    with TaskEnv(EnvConfig.load(args.task)) as env, SimWindow(env, title="PANDA IMITATION LEARNING - Teaching") as window:
        lesson = Lesson(env, DemoStore.create_or_open(path, "human", env), operator)
        window.set_view(**config.cameras[args.task])
        window.on_key = lesson.on_key
        window.on_focus_lost = operator.release_all
        while not window.should_close:
            lesson.tick(window.camera.azimuth)
            if lesson.new_scene:
                window.snap()
                lesson.new_scene = False
            status = status_text(lesson, operator, env.config.control_freq)
            window.show(status, TEACH_HELP if operator.show_help else "")
    print(f"{lesson.kept} demonstrations in {path}")


if __name__ == "__main__":
    main()
