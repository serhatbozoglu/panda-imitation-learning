"""Comparison charts, from the JSON files written by evaluate.py and human_trial.py.

Usage: uv run python scripts/plot_comparison.py {mastery,correction,cell} --out chart.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from panda_imitation_learning.paths import RESULTS_DIR  # noqa: E402
from panda_imitation_learning.viz.training_plot import AXIS, GRID, INK, MUTED, SURFACE, TRAIN_COLOR  # noqa: E402

LEARNED = "chunked_human_050"


def load(name: str) -> list[dict]:
    return json.loads((RESULTS_DIR / "metrics" / f"{name}.json").read_text())["episodes"]


def runs(area: str, label: str) -> list[list[dict]]:
    return [load(f"lift{area}_test_{label}_seed{seed}") for seed in range(3)]


def solved_rate(episodes: list[dict]) -> float:
    return sum(e["solved"] for e in episodes) / len(episodes)


def new_figure(title: str, subtitle: str, note: str) -> Figure:
    figure = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=SURFACE)
    figure.text(0.07, 0.92, title, color=INK, fontsize=17, weight="bold")
    figure.text(0.07, 0.87, subtitle, color=MUTED, fontsize=11)
    figure.text(0.07, 0.04, note, color=MUTED, fontsize=9, linespacing=1.5)
    return figure


def style(axes: plt.Axes) -> None:
    axes.set_facecolor(SURFACE)
    axes.tick_params(colors=MUTED, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)


def mastery() -> Figure:
    """Human, learned robot and program on the scenes the human was tested on."""
    human = load("lift_test_human_operator")
    seeds = {e["seed"] for e in human}
    learned = [e for run in runs("", LEARNED) for e in run if e["seed"] in seeds]
    program = [e for e in load("lift_test_scripted") if e["seed"] in seeds]
    groups = {"Human\n(keyboard)": human, "Robot taught\nby the human": learned, "Hand-written\nprogram": program}
    panels = {
        "Tasks solved": ([solved_rate(g) for g in groups.values()], "{:.0%}"),
        "Median time when solved": ([median(e["duration_s"] for e in g if e["solved"]) for g in groups.values()], "{:.1f} s"),
        "Attempts touching the table": (
            [sum(e["collision_steps"] > 0 for e in g) / len(g) for g in groups.values()],
            "{:.0%}",
        ),
    }
    figure = new_figure(
        "Teacher, student and program",
        f"Task: lift   |   the same {len(human)} unseen scenes, 20 s limit   |   simulation",
        f"Human: one try per scene. Taught robot: 50 demonstrations, three training runs pooled ({len(learned)} attempts).\n"
        "Small sample: the gap between human and taught robot is not conclusive.",
    )
    for index, (title, (values, form)) in enumerate(panels.items()):
        axes = figure.add_axes((0.16 + index * 0.28, 0.17, 0.22, 0.56))
        style(axes)
        colors = [TRAIN_COLOR if "taught" in name else AXIS for name in groups]
        axes.barh(range(len(groups)), values, color=colors, height=0.42)
        for row, value in enumerate(values):
            axes.annotate(form.format(value), (value, row), xytext=(7, 0), textcoords="offset points", va="center", color=INK, fontsize=13)
        axes.axvline(0, color=AXIS, linewidth=1)
        axes.set_xlim(0, (1.0 if "%" in form else max(values)) * 1.28)
        axes.set_ylim(2.5, -0.5)
        axes.set_xticks([])
        axes.set_yticks(range(len(groups)), list(groups) if index == 0 else [""] * len(groups), color=INK, fontsize=11)
        axes.set_title(title, color=MUTED, fontsize=12, loc="left", pad=14)
    return figure


def correction() -> Figure:
    """Success before and after learning from the operator's takeovers."""
    figure = new_figure(
        "What twenty corrections changed",
        "Task: lift   |   50 demonstrations, then + 20 human takeovers   |   simulation, unseen scenes",
        "Filled dots: mean. Open dots: three separate training runs, 50 scenes each. The hand-written program solves 100% in both areas.\n"
        "Not tested: whether 20 extra ordinary demonstrations would have helped as much.",
    )
    areas = {"Wider area (44 x 44 cm)\nnever shown in the lessons": "-spread22", "Taught area (6 x 6 cm)": ""}
    for index, (title, area) in enumerate(areas.items()):
        axes = figure.add_axes((0.11 + index * 0.45, 0.19, 0.36, 0.53))
        style(axes)
        rates = [[solved_rate(r) for r in runs(area, LEARNED + extra)] for extra in ("", "_fix020")]
        means = [sum(r) / len(r) for r in rates]
        axes.plot([0, 1], means, color=TRAIN_COLOR, linewidth=2)
        for x, (values, mean) in enumerate(zip(rates, means, strict=True)):
            axes.plot([x] * len(values), values, "o", color=SURFACE, markeredgecolor=TRAIN_COLOR, markersize=8, zorder=3)
            axes.plot(x, mean, "o", color=TRAIN_COLOR, markeredgecolor=SURFACE, markersize=11, zorder=4)
            side, align = ((-14, "right"), (14, "left"))[x]
            axes.annotate(f"{mean:.0%}", (x, mean), xytext=(side, 0), textcoords="offset points", ha=align, va="center", color=INK, fontsize=15)
        axes.set_xlim(-0.45, 1.45)
        axes.set_ylim(0, 1.04)
        axes.set_xticks([0, 1], ["Before", "After corrections"], color=INK, fontsize=11)
        axes.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        axes.grid(True, axis="y", color=GRID, linewidth=0.8)
        axes.set_title(title, color=MUTED, fontsize=12, loc="left", pad=14)
    return figure


def cell() -> Figure:
    """The production cell with taught and with programmed picking."""
    metrics = RESULTS_DIR / "metrics"
    groups = {
        "Robot taught\nby the human": [f"cell_test_{LEARNED}_fix020_seed{seed}" for seed in range(3)],
        "Hand-written\nprogram": ["cell_test_scripted"],
    }
    rows = []
    for names in groups.values():
        shifts = [run for name in names for run in json.loads((metrics / f"{name}.json").read_text())["runs"]]
        parts = [part for shift in shifts for part in shift["parts"]]
        placed = [part for part in parts if part["placed"]]
        first = sum(part["attempts"] == 1 for part in placed)
        minutes = sum(shift["duration_s"] for shift in shifts) / 60
        rows.append((len(placed) / len(parts), first / len(parts), len(placed) / minutes, len(parts)))
    figure = new_figure(
        "The robot works, the human watches",
        "Three work orders in a row, no new lessons between them   |   simulation, unseen part positions",
        f"Taught robot: 50 lessons + 20 corrections, three training runs pooled ({rows[0][3]} parts). Program: {rows[1][3]} parts.\n"
        "Only the picking is learned; carrying and placing are programmed in both rows. The robot may retry a part twice.",
    )
    panels = (("Parts placed", "{:.0%}"), ("Placed at the first attempt", "{:.0%}"), ("Parts per minute", "{:.1f}"))
    for index, (title, form) in enumerate(panels):
        axes = figure.add_axes((0.16 + index * 0.28, 0.22, 0.22, 0.48))
        style(axes)
        values = [row[index] for row in rows]
        axes.barh(range(2), values, color=[TRAIN_COLOR, AXIS], height=0.42)
        for row, value in enumerate(values):
            axes.annotate(form.format(value), (value, row), xytext=(7, 0), textcoords="offset points", va="center", color=INK, fontsize=13)
        axes.axvline(0, color=AXIS, linewidth=1)
        axes.set_xlim(0, (1.0 if "%" in form else max(values)) * 1.28)
        axes.set_ylim(1.5, -0.5)
        axes.set_xticks([])
        axes.set_yticks(range(2), list(groups) if index == 0 else ["", ""], color=INK, fontsize=11)
        axes.set_title(title, color=MUTED, fontsize=12, loc="left", pad=14)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chart", choices=["mastery", "correction", "cell"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} already exists")
    figure = {"mastery": mastery, "correction": correction, "cell": cell}[args.chart]()
    figure.savefig(args.out, facecolor=SURFACE)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
