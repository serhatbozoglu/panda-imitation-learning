"""Chart success rate against the number of demonstrations.

Reads the JSON files written by evaluate.py from results/metrics/.

Usage: uv run python scripts/plot_learning_curve.py --task lift --source human --out curve.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from panda_imitation_learning.data.store import SOURCE_DIRS  # noqa: E402
from panda_imitation_learning.paths import RESULTS_DIR  # noqa: E402
from panda_imitation_learning.viz.training_plot import AXIS, GRID, INK, MUTED, SURFACE, TRAIN_COLOR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="lift")
    parser.add_argument("--source", default="human", choices=list(SOURCE_DIRS))
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--method", default="chunked", help="bc or chunked")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    pattern = f"{args.task}_{args.split}_{args.method}_{args.source}_*_seed*.json"
    runs = [json.loads(path.read_text()) for path in (RESULTS_DIR / "metrics").glob(pattern)]
    runs = [run for run in runs if not run["checkpoint"].get("corrections")]
    if not runs:
        sys.exit(f"no results match {pattern}; run evaluate.py first")
    by_demos: dict[int, list[float]] = {}
    for run in runs:
        solved = [episode["solved"] for episode in run["episodes"]]
        by_demos.setdefault(run["checkpoint"]["demos"], []).append(sum(solved) / len(solved))
    demos = sorted(by_demos)
    means = [sum(by_demos[n]) / len(by_demos[n]) for n in demos]
    scenes = len(runs[0]["episodes"])

    figure, axes = plt.subplots(figsize=(12.8, 7.2), dpi=150, facecolor=SURFACE)
    figure.subplots_adjust(left=0.09, right=0.95, top=0.80, bottom=0.14)
    axes.set_facecolor(SURFACE)
    figure.text(0.09, 0.92, "How many lessons does the robot need?", color=INK, fontsize=17, weight="bold")
    subtitle = f"Task: {args.task}   |   {args.source} demonstrations   |   simulation, scenes never seen in training"
    figure.text(0.09, 0.87, subtitle, color=MUTED, fontsize=11)
    axes.plot(demos, means, color=TRAIN_COLOR, linewidth=2)
    for count in demos:
        rates = by_demos[count]
        axes.plot([count] * len(rates), rates, "o", color=SURFACE, markeredgecolor=TRAIN_COLOR, markersize=8, zorder=3)
    axes.plot(demos, means, "o", color=TRAIN_COLOR, markersize=10, markeredgecolor=SURFACE, zorder=4)
    for count, mean in zip(demos, means, strict=True):
        top = max(by_demos[count])
        axes.annotate(
            f"{mean:.0%}", (count, top), xytext=(0, 10), textcoords="offset points", ha="center", color=INK, fontsize=13
        )
    axes.set_xlim(0, max(demos) * 1.08)
    axes.set_ylim(-0.02, 1.08)
    axes.set_xticks(demos)
    axes.yaxis.set_major_formatter(PercentFormatter(1.0))
    axes.set_xlabel("Demonstrations", color=MUTED, fontsize=11)
    axes.set_ylabel("Tasks solved alone", color=MUTED, fontsize=11)
    axes.grid(True, axis="y", color=GRID, linewidth=0.8)
    axes.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    note = f"Filled dots: mean. Open dots: separate training runs, each measured on {scenes} scenes."
    figure.text(0.09, 0.03, note, color=MUTED, fontsize=9)

    out = args.out or RESULTS_DIR / "figures" / f"{args.task}_{args.split}_{args.method}_{args.source}_learning_curve.png"
    if args.out and out.exists():
        sys.exit(f"{out} already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
