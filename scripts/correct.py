"""Watch the robot on unfamiliar scenes and take over when it fails.

The cube lies in a much larger area than in the lessons. Any movement key
(or Space) takes control, Tab gives it back, Y keeps the correction.

Usage: uv run python scripts/correct.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from panda_imitation_learning.data.store import DemoStore
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.models.bc import load_policy
from panda_imitation_learning.paths import DATASET_DIR, REPO_ROOT
from panda_imitation_learning.teleop.correction import Control, CorrectionSession
from panda_imitation_learning.teleop.keyboard import HELP_TEXT, KeyboardTeleop, TeleopConfig
from panda_imitation_learning.viz.window import SimWindow

HELP = HELP_TEXT + "\nTab   give control back\nEnter   end this attempt"
DEFAULT_POLICY = REPO_ROOT / "checkpoints/lift/chunked_human_050_seed0/policy.pt"


def status_text(session: CorrectionSession) -> str:
    lines = ["PANDA IMITATION LEARNING", f"Corrections saved: {session.kept}", f"Robot alone: {session.alone}"]
    if session.control is Control.ROBOT:
        lines += ["ROBOT in control", "If it gets stuck: press W A S D R or F"]
        if session.skip_refused:
            lines.append(">> Do not skip: take over and lift the cube yourself")
    elif session.control is Control.HUMAN:
        lines += ["HUMAN in control", "Now lift the cube yourself"]
    elif session.episode is not None:
        lines.append("TASK SOLVED" if session.episode.success else f"NOT SOLVED ({session.episode.end_reason})")
        lines.append("Y  keep     N  discard" if session.intervened else "No help needed - Enter for the next scene")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--spread", type=float, default=0.22, help="cube area, metres from the table centre")
    args = parser.parse_args()
    config, operator = TeleopConfig.load(), KeyboardTeleop(TeleopConfig.load())
    path = DATASET_DIR / "corrections" / f"lift_spread{round(args.spread * 100):02d}.hdf5"
    env_config = EnvConfig.load("lift", object_spread=args.spread, horizon=1200)
    with TaskEnv(env_config) as env, SimWindow(env, title="PANDA IMITATION LEARNING - Correction") as window:
        store = DemoStore.create_or_open(path, "correction", env)
        session = CorrectionSession(env, store, operator, load_policy(args.checkpoint))
        window.set_view(**config.cameras["lift"])
        window.on_key = session.on_key
        window.on_focus_lost = operator.release_all
        while not window.should_close:
            session.tick(window.camera.azimuth)
            if session.new_scene:
                window.snap()
                session.new_scene = False
            window.show(status_text(session), HELP if operator.show_help else "")
    print(f"{session.kept} corrections in {path}; the robot solved {session.alone} scenes alone")


if __name__ == "__main__":
    main()
