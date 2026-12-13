"""Measure a controller on unseen scenes, without a window.

Usage:
    uv run python scripts/evaluate.py --task lift                              # scripted baseline
    uv run python scripts/evaluate.py --task lift --checkpoint <policy.pt>     # learned policy
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from panda_imitation_learning.control.policy import Policy
from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.envs import EnvConfig, TaskEnv
from panda_imitation_learning.evaluation.rollout import evaluate, wilson_interval
from panda_imitation_learning.models.bc import load_policy
from panda_imitation_learning.paths import RESULTS_DIR
from panda_imitation_learning.seeds import episode_seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="lift", choices=["lift", "pick_place"])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--spread", type=float, help="Lift: cube area in metres from the centre (lessons: 0.03)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    with TaskEnv(EnvConfig.load(args.task, object_spread=args.spread)) as env:
        policy: Policy
        if args.checkpoint:
            learned = load_policy(args.checkpoint)
            if learned.info.task != args.task:
                sys.exit(f"this policy learned {learned.info.task}, not {args.task}")
            policy, info = learned, vars(learned.info)
            label = f"{learned.info.method}_{learned.info.source}_{learned.info.demos:03d}"
            label += f"_fix{learned.info.corrections:03d}" if learned.info.corrections else ""
            label += f"_seed{learned.info.seed}"
        else:
            policy = ScriptedPickPolicy(env.position_scale, env.rotation_scale, align_yaw=args.task == "lift")
            info, label = {}, "scripted"
        outcomes = evaluate(env, policy, episode_seeds(args.split, args.episodes))

    solved = [o for o in outcomes if o.solved]
    low, high = wilson_interval(len(solved), len(outcomes))
    print(f"{label} on {args.task} ({args.split}): {len(solved)}/{len(outcomes)} (95% CI {low:.2f}-{high:.2f})")
    if solved:
        times = [o.duration_s for o in solved]
        print(f"completion time (simulated s): mean={np.mean(times):.2f} sd={np.std(times):.2f}")
    print(f"episodes with collisions: {sum(o.collision_steps > 0 for o in outcomes)}")
    print(f"failures: {dict(Counter(o.failure_reason for o in outcomes if not o.solved))}")
    if not args.no_save:
        area = f"-spread{round(args.spread * 100):02d}" if args.spread else ""
        path = RESULTS_DIR / "metrics" / f"{args.task}{area}_{args.split}_{label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"controller": label, "checkpoint": info, "ci95": [low, high], "episodes": [asdict(o) for o in outcomes]}
        path.write_text(json.dumps(payload, indent=1))
        print(f"saved {path}")


if __name__ == "__main__":
    main()
