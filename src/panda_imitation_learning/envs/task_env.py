"""Seeded, task-agnostic wrapper around robosuite's Panda tasks."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# robosuite warns at import time about optional parts this project does not use
# (private macros, extra robot models, whole-body IK for humanoids).
logging.disable(logging.WARNING)
import robosuite as suite  # noqa: E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.utils.placement_samplers import UniformRandomSampler  # noqa: E402

logging.disable(logging.NOTSET)
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

from panda_imitation_learning.control.safety import Workspace  # noqa: E402
from panda_imitation_learning.paths import CONFIG_DIR  # noqa: E402

Observation = dict[str, np.ndarray]

PROPRIO_KEYS = (
    "robot0_joint_pos",
    "robot0_joint_vel",
    "robot0_eef_pos",
    "robot0_eef_quat_site",
    "robot0_gripper_qpos",
    "robot0_gripper_qvel",
)


@dataclass(frozen=True)
class EnvConfig:
    """Everything needed to rebuild an environment exactly."""

    env_name: str
    objects: tuple[str, ...]
    horizon: int
    workspace_low: tuple[float, float, float]
    workspace_high: tuple[float, float, float]
    control_freq: int = 20
    success_hold_steps: int = 10
    model_seed: int = 0
    cameras: tuple[str, ...] = ()
    camera_size: int = 84
    object_spread: float | None = None  # Lift only: cube placed within +-spread metres (robosuite default 0.03)

    def __post_init__(self) -> None:
        for name in ("objects", "workspace_low", "workspace_high", "cameras"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @classmethod
    def load(cls, task: str, **overrides: Any) -> EnvConfig:
        """Load ``configs/env_<task>.yaml`` (or an explicit path)."""
        path = Path(task) if task.endswith(".yaml") else CONFIG_DIR / f"env_{task}.yaml"
        return cls(**{**yaml.safe_load(path.read_text()), **overrides})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepResult:
    """Outcome of one control step."""

    obs: Observation
    action: np.ndarray  # the action actually executed, after safety limits
    reward: float
    success: bool  # instantaneous task condition
    solved: bool  # condition held for ``success_hold_steps``
    timeout: bool
    limited: bool  # the workspace limit changed the action
    collision: bool  # robot touched something other than a task object


@contextmanager
def _numpy_seed(seed: int) -> Iterator[None]:
    """Seed the global NumPy RNG (the one robosuite uses), then restore it."""
    previous = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(previous)


class TaskEnv:
    """A Panda task whose episodes are fully determined by an integer seed.

    Actions are 7-D in [-1, 1]: end-effector translation (3), rotation (3) and
    gripper (-1 open, +1 closed). robosuite's operational space controller
    turns them into joint torques.

    The model is built once from ``model_seed``: robosuite's default "hard
    reset" would also resample the cube size, an unobserved nuisance variable.
    """

    def __init__(self, config: EnvConfig) -> None:
        self.config = config
        self.workspace = Workspace(config.workspace_low, config.workspace_high)
        use_cameras = bool(config.cameras)
        camera_args: dict[str, Any] = (
            {
                "camera_names": list(config.cameras),
                "camera_heights": config.camera_size,
                "camera_widths": config.camera_size,
            }
            if use_cameras
            else {}
        )
        task_args: dict[str, Any] = {}
        if config.object_spread is not None:
            if config.env_name != "Lift":
                raise ValueError("object_spread is only supported for Lift")
            spread = [-config.object_spread, config.object_spread]
            task_args["placement_initializer"] = UniformRandomSampler(
                name="ObjectSampler",
                x_range=spread,
                y_range=spread,
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=np.array((0.0, 0.0, 0.8)),
                z_offset=0.01,
            )
        with _numpy_seed(config.model_seed):
            self._env = suite.make(
                config.env_name,
                robots="Panda",
                controller_configs=load_composite_controller_config(controller=None, robot="Panda"),
                has_renderer=False,
                has_offscreen_renderer=use_cameras,
                use_camera_obs=use_cameras,
                use_object_obs=True,
                control_freq=config.control_freq,
                horizon=config.horizon,
                ignore_done=True,
                hard_reset=False,
                **camera_args,
                **task_args,
            )
        osc = self._env.robots[0].part_controllers["right"]
        self.position_scale = float(osc.output_max[0])
        self.rotation_scale = float(osc.output_max[3])
        self.action_dim: int = self._env.action_dim
        self.seed: int | None = None
        self._obs: Observation = {}
        self._steps = 0
        self._held = 0
        self._classify_geoms()

    # -- episode ---------------------------------------------------------
    def reset(self, seed: int) -> Observation:
        """Start the episode identified by ``seed``."""
        with _numpy_seed(seed):
            raw = self._env.reset()
        self.seed = seed
        self._steps = 0
        self._held = 0
        self._obs = self._convert(raw)
        return self._obs

    def step(self, action: np.ndarray) -> StepResult:
        """Apply safety limits, advance one control period, return the outcome."""
        if self.seed is None:
            raise RuntimeError("call reset(seed) before step()")
        executed, limited = self.workspace.limit(
            np.asarray(action, dtype=np.float64), self._obs["robot0_eef_pos"], self.position_scale
        )
        raw, reward, _, _ = self._env.step(executed)
        self._obs = self._convert(raw)
        self._steps += 1
        success = bool(self._env._check_success())
        self._held = self._held + 1 if success else 0
        return StepResult(
            obs=self._obs,
            action=executed,
            reward=float(reward),
            success=success,
            solved=self._held >= self.config.success_hold_steps,
            timeout=self._steps >= self.config.horizon,
            limited=limited,
            collision=self._has_collision(),
        )

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> TaskEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- state -----------------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        """Flattened simulator state: time, qpos, qvel."""
        return np.asarray(self._env.sim.get_state().flatten()).copy()

    def set_state(self, state: np.ndarray) -> Observation:
        """Show a recorded state (for playback and image re-rendering).

        This does not restore the controller's internal goal; to re-execute
        an episode use ``reset(seed)`` followed by the recorded actions.
        """
        self._env.sim.set_state_from_flattened(np.asarray(state))
        self._env.sim.forward()
        self._obs = self._convert(self._env._get_observations(force_update=True))
        return self._obs

    @property
    def sim_time(self) -> float:
        return float(self._env.sim.data.time)

    @property
    def model_xml(self) -> str:
        return self._env.sim.model.get_xml()

    @property
    def model_hash(self) -> str:
        """Fingerprint of the physics, used to refuse mismatched replays."""
        model = self.mj_model
        digest = hashlib.sha256()
        for field in ("body_mass", "body_inertia", "geom_size", "geom_friction", "jnt_range", "actuator_gainprm"):
            digest.update(np.ascontiguousarray(getattr(model, field)).tobytes())
        return digest.hexdigest()[:16]

    @property
    def mj_model(self) -> Any:
        """Raw ``mujoco.MjModel`` (for rendering)."""
        return self._env.sim.model._model

    @property
    def mj_data(self) -> Any:
        """Raw ``mujoco.MjData`` (for rendering)."""
        return self._env.sim.data._data

    @property
    def target_pos(self) -> np.ndarray | None:
        """Centre of the target compartment, or None without a single target."""
        placements = getattr(self._env, "target_bin_placements", None)
        if placements is None or len(self.config.objects) != 1:
            return None
        return np.array(placements[self._env.object_id])

    @property
    def placed(self) -> dict[str, bool]:
        """Which objects are released in their own compartment (empty if not a bin task)."""
        flags = getattr(self._env, "objects_in_bins", None)
        if flags is None:
            return {}
        in_bin = {obj.name: bool(flag) for obj, flag in zip(self._env.objects, flags, strict=True)}
        return {name: in_bin[name] for name in self.config.objects}

    # -- internals -------------------------------------------------------
    def _convert(self, raw: dict[str, Any]) -> Observation:
        """Select and rename robosuite observations to a task-independent schema.

        A single object is called ``object``; several keep their own names.
        """
        obs = {key: np.asarray(raw[key], dtype=np.float64) for key in PROPRIO_KEYS}
        for name in self.config.objects:
            label = "object" if len(self.config.objects) == 1 else name
            obs[f"{label}_pos"] = np.asarray(raw[f"{name}_pos"], dtype=np.float64)
            obs[f"{label}_quat"] = np.asarray(raw[f"{name}_quat"], dtype=np.float64)
        if self.target_pos is not None:
            obs["target_pos"] = self.target_pos
        for camera in self.config.cameras:
            # robosuite returns OpenGL images (origin bottom-left); store upright.
            obs[f"{camera}_image"] = np.asarray(raw[f"{camera}_image"])[::-1].copy()
        return obs

    def _classify_geoms(self) -> None:
        model = self.mj_model
        self._robot_geoms: set[int] = set()
        self._object_geoms: set[int] = set()
        for geom in range(model.ngeom):
            body = model.body(model.geom_bodyid[geom]).name
            if body.startswith(("robot0_", "gripper0_")):
                self._robot_geoms.add(geom)
            elif body.startswith(self.config.objects):
                self._object_geoms.add(geom)

    def _has_collision(self) -> bool:
        data = self.mj_data
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist > 0:
                continue
            pair = {int(contact.geom1), int(contact.geom2)}
            if len(pair & self._robot_geoms) == 1 and not pair & self._object_geoms:
                return True
        return False
