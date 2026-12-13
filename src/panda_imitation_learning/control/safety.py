"""Action limits applied to every controller: human, scripted and learned."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Workspace:
    """Axis-aligned box that commanded end-effector targets may not leave."""

    def __init__(self, low: Sequence[float], high: Sequence[float]) -> None:
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        if self.low.shape != (3,) or self.high.shape != (3,) or np.any(self.low >= self.high):
            raise ValueError("workspace needs 3-D bounds with low < high")

    def limit(self, action: np.ndarray, eef_pos: np.ndarray, position_scale: float) -> tuple[np.ndarray, bool]:
        """Clip an action to [-1, 1] and keep its position target inside the box.

        Returns the safe action and whether the *workspace* changed it. A hand
        already outside the box may always move back towards it.
        """
        if not np.all(np.isfinite(action)):
            raise ValueError(f"non-finite action: {action}")
        safe = np.clip(action, -1.0, 1.0)
        target = eef_pos + safe[:3] * position_scale
        bounded = np.clip(target, np.minimum(self.low, eef_pos), np.maximum(self.high, eef_pos))
        translation = (bounded - eef_pos) / position_scale
        limited = not np.allclose(translation, safe[:3], atol=1e-9)
        if limited:
            safe[:3] = translation
        return safe, limited
