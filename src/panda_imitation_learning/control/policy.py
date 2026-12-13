"""The interface shared by scripted and learned controllers."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Maps the current observation to an action."""

    def reset(self) -> None:
        """Forget everything about the previous episode."""

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Return a 7-D action in [-1, 1]."""
