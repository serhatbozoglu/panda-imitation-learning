"""Behavior cloning: episode-level split and training loop."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from panda_imitation_learning.data.episode import Episode
from panda_imitation_learning.models.bc import FEATURES, BCNetwork
from panda_imitation_learning.paths import CONFIG_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    method: str
    features: str
    chunk_size: int
    execute_steps: int
    input_noise: float
    hidden_sizes: list[int]
    learning_rate: float
    weight_decay: float
    batch_size: int
    steps: int
    eval_every: int
    validation_fraction: float
    drop_idle: bool

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "train_chunked.yaml") -> TrainConfig:
        return cls(**yaml.safe_load(path.read_text()))


@dataclass(frozen=True)
class Metrics:
    step: int
    train_loss: float
    validation_loss: float | None  # None when there is no held-out episode


@dataclass(frozen=True)
class TrainResult:
    network: BCNetwork
    train_episodes: list[int]  # indices into the given episodes
    validation_episodes: list[int]
    history: list[Metrics]


def split_episodes(count: int, validation_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Randomly split whole episodes; a single episode leaves nothing to validate on."""
    if count < 1:
        raise ValueError("no episodes to train on")
    held_out = 0 if count == 1 else max(1, round(count * validation_fraction))
    order = np.random.default_rng(seed).permutation(count)
    return sorted(order[held_out:].tolist()), sorted(order[:held_out].tolist())


def active_steps(actions: np.ndarray, settle: int = 10) -> np.ndarray:
    """Mask out pauses: no motion, and the gripper command is not recent."""
    moving = np.any(np.abs(actions[:, :6]) > 1e-6, axis=1)
    changes = np.flatnonzero(np.diff(actions[:, 6], prepend=-1.0) != 0)
    gripping = np.zeros(len(actions), dtype=bool)
    for start in changes:
        gripping[start : start + settle] = True
    return moving | gripping


def to_arrays(episodes: list[Episode], config: TrainConfig) -> tuple[np.ndarray, np.ndarray]:
    """Inputs ``(N, F)`` and the actions that follow each of them ``(N, chunk_size, 7)``.

    A sequence running past the end of its episode repeats the last action.
    """
    features, actions = [], []
    for episode in episodes:
        keep = active_steps(episode.actions) if config.drop_idle else np.ones(len(episode), dtype=bool)
        features.append(FEATURES[config.features](episode.obs)[keep])
        kept = episode.actions[keep].astype(np.float32)
        following = np.arange(len(kept))[:, None] + np.arange(config.chunk_size)
        actions.append(kept[np.minimum(following, len(kept) - 1)])
    return np.concatenate(features), np.concatenate(actions)


def train(
    episodes: list[Episode],
    config: TrainConfig,
    seed: int = 0,
    on_metrics: Callable[[Metrics], None] | None = None,
    corrections: list[Episode] | None = None,
) -> TrainResult:
    """Train on ``episodes`` for a fixed number of steps and return the final network.

    ``corrections`` are human segments that are always trained on.

    Validation loss is only reported, not used to pick a checkpoint: lower
    one-step error did not mean more solved tasks (DECISION_LOG ADR-007).
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, validation_ids = split_episodes(len(episodes), config.validation_fraction, seed)

    def load(chosen: list[Episode]) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = to_arrays(chosen, config)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    x, y = load([episodes[i] for i in train_ids] + (corrections or []))
    held_out = load([episodes[i] for i in validation_ids]) if validation_ids else None
    network = BCNetwork(x.shape[1], config.hidden_sizes, config.chunk_size).to(device)
    network.set_normalisation(x)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_function = nn.MSELoss()

    @torch.no_grad()
    def measure(step: int) -> Metrics:
        network.eval()
        train_loss = loss_function(network(x), y).item()
        validation = loss_function(network(held_out[0]), held_out[1]).item() if held_out else None
        network.train()
        return Metrics(step, train_loss, validation)

    history: list[Metrics] = []
    for step in range(config.steps + 1):
        if step % config.eval_every == 0 or step == config.steps:
            metrics = measure(step)
            history.append(metrics)
            if on_metrics is not None:
                on_metrics(metrics)
        if step == config.steps:
            break
        batch = torch.randint(len(x), (config.batch_size,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss_function(network(x[batch], config.input_noise), y[batch]).backward()
        optimizer.step()

    logger.info("trained on %d steps from %d episodes (%s)", len(x), len(train_ids), device)
    return TrainResult(network, train_ids, validation_ids, history)
