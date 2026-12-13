"""State-based behavior cloning: the features, the network, and the policy.

    a_pred = pi(o),   loss = mean((a_pred - a_human)^2)

With chunking, ``a_pred`` is the sequence of the next ``chunk_size`` actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn


def _rotation_6d(quat: np.ndarray) -> np.ndarray:
    """First two rotation-matrix columns: unlike q and -q, these are unique."""
    return Rotation.from_quat(quat).as_matrix()[..., :2].reshape(*quat.shape[:-1], 6)


def absolute_features(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Policy input, for one step ``(F,)`` or an episode ``(T, F)``.

    Uses the simulator's exact object pose: privileged information that a
    camera-based policy would have to infer.
    """
    eef = obs["robot0_eef_pos"]
    parts = [
        eef,
        _rotation_6d(obs["robot0_eef_quat_site"]),
        obs["robot0_gripper_qpos"],
        obs["object_pos"],
        _rotation_6d(obs["object_quat"]),
        obs["object_pos"] - eef,
    ]
    if "target_pos" in obs:
        target = np.broadcast_to(obs["target_pos"], eef.shape)
        parts.append(target - obs["object_pos"])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def relative_features(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Policy input describing the object as seen from the hand.

    Leaving out absolute horizontal positions lets one demonstration teach
    the same motion everywhere on the table. The relative yaw is encoded with
    period 90 degrees, because a cube looks the same after a quarter turn.
    """
    eef = obs["robot0_eef_pos"]
    hand = Rotation.from_quat(obs["robot0_eef_quat_site"]).as_matrix()
    item = Rotation.from_quat(obs["object_quat"]).as_matrix()
    hand_yaw = np.arctan2(hand[..., 1, 1], hand[..., 0, 1])
    object_yaw = np.arctan2(item[..., 1, 0], item[..., 0, 0])
    turn = 4.0 * (object_yaw - hand_yaw)
    parts = [
        obs["object_pos"] - eef,
        np.stack([np.sin(turn), np.cos(turn)], axis=-1),
        hand[..., :, 2],  # pointing direction of the hand: reveals tilt
        obs["robot0_gripper_qpos"],
        eef[..., 2:3],
        obs["object_pos"][..., 2:3],
    ]
    if "target_pos" in obs:
        parts.append(np.broadcast_to(obs["target_pos"], eef.shape) - eef)
    return np.concatenate(parts, axis=-1).astype(np.float32)


FEATURES = {"absolute": absolute_features, "relative": relative_features}


class BCNetwork(nn.Module):
    """MLP with built-in input normalisation; ``(N, F) -> (N, chunk_size, 7)`` in [-1, 1]."""

    def __init__(self, inputs: int, hidden_sizes: list[int], chunk_size: int = 1) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("std", torch.ones(inputs))
        layers: list[nn.Module] = []
        width = inputs
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.layers = nn.Sequential(*layers, nn.Linear(width, 7 * chunk_size), nn.Tanh())

    def set_normalisation(self, features: torch.Tensor) -> None:
        """Fit to *training* features only; constant features stay unscaled."""
        std = features.std(dim=0, unbiased=False)
        self.mean.copy_(features.mean(dim=0))
        self.std.copy_(torch.where(std < 1e-3, torch.ones_like(std), std))

    def forward(self, features: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
        """``noise`` is the standard deviation added to normalised inputs during training."""
        scaled = (features - self.mean) / self.std
        if noise > 0:
            scaled = scaled + noise * torch.randn_like(scaled)
        return self.layers(scaled.clamp(-10.0, 10.0)).view(-1, self.chunk_size, 7)


@dataclass(frozen=True)
class CheckpointInfo:
    """Where a policy came from; shown on screen and stored with results."""

    task: str
    source: str  # human, scripted or correction
    demos: int  # successful demonstrations used, including validation ones
    train_demos: int
    step: int
    seed: int
    method: str = "bc"
    features: str = "absolute"
    execute_steps: int = 1
    corrections: int = 0  # corrected episodes added to the demonstrations


class BCPolicy:
    """Runs a trained network as a :class:`~panda_imitation_learning.control.policy.Policy`."""

    def __init__(self, network: BCNetwork, info: CheckpointInfo) -> None:
        self.network = network.cpu().eval()
        self.info = info
        self._features = FEATURES[info.features]
        self._plan: list[np.ndarray] = []

    def reset(self) -> None:
        """Drop the rest of the current action sequence."""
        self._plan = []

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if not self._plan:
            plan = self.network(torch.from_numpy(self._features(obs))[None])[0]
            self._plan = list(plan[: self.info.execute_steps].numpy().astype(np.float64))
        action = self._plan.pop(0)
        action[6] = 1.0 if action[6] > 0 else -1.0
        return action

    @classmethod
    def untrained(cls, task: str, sample_obs: dict[str, np.ndarray], hidden_sizes: list[int]) -> BCPolicy:
        """Random weights: the robot before its first lesson."""
        torch.manual_seed(0)
        network = BCNetwork(len(absolute_features(sample_obs)), hidden_sizes)
        features = torch.from_numpy(absolute_features(sample_obs))
        network.mean.copy_(features)  # centred, so that it responds to changes rather than saturating
        return cls(network, CheckpointInfo(task, "none", 0, 0, 0, 0))


def save_checkpoint(path: Path, network: BCNetwork, info: CheckpointInfo, hidden_sizes: list[int]) -> None:
    payload: dict[str, Any] = {
        "weights": {k: v.detach().cpu().clone() for k, v in network.state_dict().items()},
        "hidden_sizes": list(hidden_sizes),
        "chunk_size": network.chunk_size,
        "info": vars(info),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_policy(path: Path) -> BCPolicy:
    if not path.exists():
        raise SystemExit(f"No trained robot at {path}. Train one first or download the data package (see README).")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    network = BCNetwork(len(payload["weights"]["mean"]), payload["hidden_sizes"], payload.get("chunk_size", 1))
    network.load_state_dict(payload["weights"])
    return BCPolicy(network, CheckpointInfo(**payload["info"]))
