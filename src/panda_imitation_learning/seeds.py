"""Disjoint seed ranges, so evaluation episodes can never appear in training data.

An episode's initial condition is fully determined by its seed, which makes
"no test leakage" a property that can be checked rather than promised.
"""

from __future__ import annotations

DEMO_SEEDS = range(0, 100_000)
VALIDATION_SEEDS = range(100_000, 200_000)
TEST_SEEDS = range(200_000, 300_000)

SEED_RANGES = {"demo": DEMO_SEEDS, "validation": VALIDATION_SEEDS, "test": TEST_SEEDS}


def episode_seeds(split: str, count: int, offset: int = 0) -> list[int]:
    """Return ``count`` consecutive seeds from the named range."""
    selected = SEED_RANGES[split][offset : offset + count]
    if len(selected) != count:
        raise ValueError(f"split {split!r} cannot provide {count} seeds at offset {offset}")
    return list(selected)
