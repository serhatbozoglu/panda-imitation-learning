"""HDF5 demonstration files, following robomimic's group layout.

One file holds one task from one source. Who produced the data (human,
scripted, correction) is fixed when the file is created and can never mix.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from panda_imitation_learning.data.episode import Episode
from panda_imitation_learning.envs.task_env import EnvConfig, TaskEnv
from panda_imitation_learning.paths import DATASET_DIR

SOURCE_DIRS = {"human": "demonstrations", "correction": "corrections", "scripted": "scripted"}
STEP_FIELDS = ("actions", "rewards", "successes", "limited", "collisions", "interventions", "wall_times")


def dataset_path(task: str, source: str) -> Path:
    return DATASET_DIR / SOURCE_DIRS[source] / f"{task}.hdf5"


class DemoStore:
    """Append-only access to one demonstration file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def create_or_open(cls, path: Path, source: str, env: TaskEnv) -> DemoStore:
        """Open for appending; refuse a file from another source or environment."""
        if source not in SOURCE_DIRS:
            raise ValueError(f"unknown source {source!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        config = json.dumps(env.config.to_dict(), sort_keys=True)
        with h5py.File(path, "a") as file:
            if "data" not in file:
                data = file.create_group("data")
                data.attrs["source"] = source
                data.attrs["env_config"] = config
                data.attrs["model_hash"] = env.model_hash
                data.attrs["model_file"] = env.model_xml
                env_args = {"env_name": env.config.env_name, "type": 1, "env_kwargs": env.config.to_dict()}
                data.attrs["env_args"] = json.dumps(env_args)
            attrs = file["data"].attrs
            for name, value in (("source", source), ("env_config", config), ("model_hash", env.model_hash)):
                stored = attrs[name]
                if name == "env_config":  # fill in settings added after the file was recorded
                    stored = json.dumps(EnvConfig(**json.loads(stored)).to_dict(), sort_keys=True)
                if stored != value:
                    raise ValueError(f"{path} was recorded with a different {name}; use another file")
        return cls(path)

    def _attr(self, name: str) -> str:
        with h5py.File(self.path, "r") as file:
            return str(file["data"].attrs[name])

    @property
    def source(self) -> str:
        return self._attr("source")

    @property
    def model_hash(self) -> str:
        return self._attr("model_hash")

    @property
    def env_config(self) -> EnvConfig:
        return EnvConfig(**json.loads(self._attr("env_config")))

    def names(self) -> list[str]:
        """Completely written demonstrations, in recording order."""
        with h5py.File(self.path, "r") as file:
            done = [name for name, group in file["data"].items() if group.attrs.get("complete", False)]
        return sorted(done, key=lambda name: int(name.removeprefix("demo_")))

    def append(self, episode: Episode) -> str:
        """Write one episode; ``complete`` is set last so a crash leaves no half demo."""
        with h5py.File(self.path, "a") as file:
            data = file["data"]
            numbers = [int(name.removeprefix("demo_")) for name in data]
            name = f"demo_{max(numbers, default=-1) + 1}"
            group = data.create_group(name)
            for key, values in episode.obs.items():
                group.create_dataset(f"obs/{key}", data=values, compression="gzip")
            for field in STEP_FIELDS:
                group.create_dataset(field, data=getattr(episode, field), compression="gzip")
            group.create_dataset("states", data=episode.states, compression="gzip")
            dones = np.zeros(len(episode), dtype=np.int64)
            dones[-1] = 1
            group.create_dataset("dones", data=dones)
            group.attrs["num_samples"] = len(episode)
            group.attrs["seed"] = episode.seed
            group.attrs["success"] = episode.success
            group.attrs["end_reason"] = episode.end_reason
            group.attrs["recorded_at"] = datetime.now(timezone.utc).isoformat()
            group.attrs["complete"] = True
        return name

    def read_seed(self, name: str) -> int:
        with h5py.File(self.path, "r") as file:
            return int(file["data"][name].attrs["seed"])

    def read(self, name: str) -> Episode:
        with h5py.File(self.path, "r") as file:
            group = file["data"][name]
            steps = {field: group[field][()] for field in STEP_FIELDS if field in group}
            # Files from before this field existed hold single-controller demonstrations.
            steps.setdefault("interventions", np.ones(len(group["actions"]), dtype=bool))
            return Episode(
                seed=int(group.attrs["seed"]),
                obs={key: values[()] for key, values in group["obs"].items()},
                states=group["states"][()],
                success=bool(group.attrs["success"]),
                end_reason=str(group.attrs["end_reason"]),
                **steps,
            )
