"""Train the robot on recorded demonstrations, with a live chart.

Usage: uv run python scripts/train.py --task lift [--demos 5] [--no-plot]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

from panda_imitation_learning.data.store import SOURCE_DIRS, DemoStore, dataset_path
from panda_imitation_learning.models.bc import CheckpointInfo, save_checkpoint
from panda_imitation_learning.paths import REPO_ROOT
from panda_imitation_learning.training.bc import TrainConfig, split_episodes, train
from panda_imitation_learning.viz.training_plot import TrainingPlot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--source", default="human", choices=list(SOURCE_DIRS))
    parser.add_argument("--config", type=Path, help="default: configs/train_chunked.yaml")
    parser.add_argument("--demos", type=int, help="use only the first N successful demonstrations")
    parser.add_argument("--corrections", type=Path, help="also learn from the human parts of this correction file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--data", type=Path, help="demonstration file (default: the task's own)")
    parser.add_argument("--video", type=Path, help="also save the chart's progress as an MP4")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()
    if args.video and args.video.exists():
        sys.exit(f"{args.video} already exists")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    path = args.data or dataset_path(args.task, args.source)
    if not path.exists():
        sys.exit(f"no demonstrations yet: {path}\nrecord some with: uv run python scripts/teach.py --task {args.task}")
    store = DemoStore(path)
    if store.source != args.source:
        sys.exit(f"{path} holds {store.source} demonstrations, not {args.source}")
    episodes = [e for e in map(store.read, store.names()) if e.success]
    if not episodes or (args.demos and len(episodes) < args.demos):
        sys.exit(f"only {len(episodes)} successful demonstrations available")
    episodes = episodes[: args.demos]

    corrected = []
    if args.corrections:
        fixes = DemoStore(args.corrections)
        if fixes.source != "correction":
            sys.exit(f"{args.corrections} does not hold corrections")
        corrected = [e for e in map(fixes.read, fixes.names()) if e.success]
    segments = [segment for episode in corrected for segment in episode.human_segments()]

    config = TrainConfig.load(args.config) if args.config else TrainConfig.load()
    train_ids, held_out = split_episodes(len(episodes), config.validation_fraction, args.seed)
    subtitle = (
        f"Task: {args.task}   |   {args.source} demonstrations: {len(train_ids)} for training, "
        f"{len(held_out)} held out" + (f"   |   corrected episodes: {len(corrected)}" if corrected else "")
    )
    plot = TrainingPlot(subtitle, config.steps, live=not args.no_plot, video_path=args.video)
    result = train(episodes, config, args.seed, on_metrics=plot.update, corrections=segments)

    out = args.out or REPO_ROOT / "checkpoints" / args.task / f"{config.method}_{args.source}_{len(episodes):03d}"
    if not args.out:
        out = out.with_name(out.name + (f"_fix{len(corrected):03d}" if corrected else "") + f"_seed{args.seed}")
    info = CheckpointInfo(
        task=args.task,
        source=args.source,
        demos=len(episodes),
        train_demos=len(train_ids),
        step=config.steps,
        seed=args.seed,
        method=config.method,
        features=config.features,
        execute_steps=config.execute_steps,
        corrections=len(corrected),
    )
    save_checkpoint(out / "policy.pt", result.network, info, config.hidden_sizes)
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "validation_loss"])
        writer.writerows([m.step, m.train_loss, m.validation_loss] for m in result.history)
    plot.save(out / "training.png")
    plot.finish_video()

    if not held_out:
        print("One demonstration only: nothing held out, so the chart cannot show generalisation.")
    print(f"saved {out / 'policy.pt'}")
    print("A low error means good imitation of recorded steps, not success; measure that with evaluate.py")
    plot.wait()


if __name__ == "__main__":
    main()
