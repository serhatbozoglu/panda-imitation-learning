"""Production cell: the robot runs the production cell, the human only watches.

Usage:
  uv run python scripts/cell.py                    # live window
  uv run python scripts/cell.py --video out.mp4
  uv run python scripts/cell.py --runs 10 --no-window   # measure, test seeds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from panda_imitation_learning.control.cell import CellConfig, CellController, Stage
from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.envs.cell import ProductionCell
from panda_imitation_learning.models.bc import load_policy
from panda_imitation_learning.paths import REPO_ROOT, RESULTS_DIR
from panda_imitation_learning.seeds import episode_seeds
from panda_imitation_learning.viz.window import SimWindow

DEFAULT_POLICY = REPO_ROOT / "checkpoints/lift/chunked_human_050_fix020_seed0/policy.pt"
VIEW = {"lookat": (0.15, 0.12, 0.86), "distance": 2.55, "azimuth": 212.0, "elevation": -24.0}


def status(controller: CellController, taught: str) -> str:
    minutes, seconds = divmod(int(controller.report.duration_s), 60)
    lines = ["PANDA IMITATION LEARNING", taught, ""]
    if controller.stage is not Stage.DONE:
        lines += [
            f"Order {controller.order_index + 1}/{len(controller.config.orders)}: {controller.order.name}",
            f"Parts: {controller.order_done} / {controller.order_size}",
        ]
    lines += [
        f"Robot: {controller.stage.value.strip()}",
        "Human: watching",
        "",
        f"Placed: {controller.placed}",
        f"Left for the human: {controller.set_aside}",
        f"Time: {minutes}:{seconds:02d}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", action="store_true", help="show the explanatory text in the picture")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--programmed", action="store_true", help="pick with the hand-written controller instead")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--skip", type=int, default=0, help="leave out the first seeds (2 were used in development)")
    parser.add_argument("--no-window", action="store_true", help="measure only; uses the test seeds and saves JSON")
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if args.video and args.video.exists():
        sys.exit(f"{args.video} already exists")
    config = CellConfig.load()
    with ProductionCell(config.env) as cell:
        if args.programmed:
            policy, taught, label = ScriptedPickPolicy(cell.position_scale, cell.rotation_scale), "Programmed picking", "scripted"
        else:
            policy = load_policy(args.checkpoint)
            info, label = policy.info, args.checkpoint.parent.name
            taught = f"Taught by a human: {info.demos} lessons + {info.corrections} corrections"
        seeds = episode_seeds("test" if args.no_window else "validation", args.skip + args.runs)[args.skip :]
        reports = []
        if args.no_window:
            for seed in seeds:
                controller = CellController(cell, policy, config, seed)
                while controller.tick():
                    pass
                reports.append({"seed": seed, **controller.report.to_dict()})
        else:
            with SimWindow(cell, title="PANDA IMITATION LEARNING - Production cell", inset_camera=None, video_path=args.video, labels=args.labels) as window:
                window.set_view(**VIEW)
                for seed in seeds:
                    controller = CellController(cell, policy, config, seed)
                    window.snap()
                    while controller.tick() and not window.should_close:
                        window.show(status(controller, taught))
                    for _ in range(3 * cell.config.control_freq):
                        if window.should_close:
                            break
                        window.show(status(controller, taught))
                    reports.append({"seed": seed, **controller.report.to_dict()})
    parts = [p for r in reports for p in r["parts"]]
    if not parts:
        return
    placed = [p for p in parts if p["placed"]]
    first = sum(p["attempts"] == 1 for p in placed)
    minutes = sum(r["duration_s"] for r in reports) / 60
    print(
        f"{label}: placed {len(placed)}/{len(parts)}, at the first attempt {first}, "
        f"left for the human {len(parts) - len(placed)}, {len(placed) / minutes:.1f} parts/min"
    )
    if args.no_window:
        path = RESULTS_DIR / "metrics" / f"cell_test_{label}.json"
        path.write_text(json.dumps({"controller": label, "runs": reports}, indent=1))
        print(f"saved {path}")


if __name__ == "__main__":
    main()
