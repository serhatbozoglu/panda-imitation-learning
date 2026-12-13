"""The production cell: a belt brings parts, two trays receive them.

Built on robosuite's Lift (same robot, table and controller), so that a policy
taught on Lift meets the physics it learned in.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

from panda_imitation_learning.envs.task_env import EnvConfig, Observation, TaskEnv

TABLE_Z = 0.80
PART_HALF = 0.021  # metres; the lessons used a cube of the same size
COLORS = {"red": (0.80, 0.16, 0.14), "blue": (0.16, 0.40, 0.85), "green": (0.18, 0.62, 0.30)}
TRAY_CENTRES = {"left": (-0.02, -0.26), "right": (-0.02, 0.26)}  # as seen from the front camera
TRAY_HALF = (0.135, 0.105)
SLOTS = [(x, y) for x in (-0.06, 0.06) for y in (-0.06, 0.0, 0.06)]
BELT_SPACING = 0.17
BELT_SPEED = 0.2  # m/s
BELT_END = 1.15
LAMPS = {"green": (0.1, 0.9, 0.3), "amber": (1.0, 0.65, 0.05), "red": (1.0, 0.1, 0.1)}
N_PARTS = 6


def _geom(parent: ET.Element, name: str, kind: str, size: tuple, pos: tuple, rgb: tuple, solid: bool, **extra: str) -> None:
    contact = "1" if solid else "0"
    attributes = {
        "name": name,
        "type": kind,
        "size": " ".join(map(str, size)),
        "pos": " ".join(map(str, pos)),
        "rgba": " ".join(map(str, (*rgb, 1.0))),
        "contype": contact,
        "conaffinity": contact,
        "group": "1",
    }
    ET.SubElement(parent, "geom", {**attributes, **extra})


def _add_fixtures(world: ET.Element) -> None:
    dark, steel = (0.13, 0.14, 0.16), (0.55, 0.57, 0.60)
    # Belt: painted flush on the table, then a solid extension in front of it.
    _geom(world, "belt_table", "box", (0.25, 0.075, 0.0005), (0.15, 0, TABLE_Z + 0.0005), dark, solid=False)
    half = (BELT_END - 0.4) / 2
    _geom(world, "belt_feed", "box", (half, 0.075, 0.03), (0.4 + half, 0, TABLE_Z - 0.03), dark, solid=True)
    for side in (-1, 1):
        _geom(world, f"belt_rail{side}", "box", (half, 0.008, 0.035), (0.4 + half, side * 0.083, TABLE_Z - 0.028), steel, solid=False)
        _geom(world, f"belt_leg{side}", "box", (0.02, 0.02, 0.37), (BELT_END - 0.06, side * 0.06, 0.37), steel, solid=False)
    for tray, (x, y) in TRAY_CENTRES.items():
        hx, hy = TRAY_HALF
        tint = (0.82, 0.84, 0.86)
        _geom(world, f"{tray}_floor", "box", (hx, hy, 0.001), (x, y, TABLE_Z + 0.001), (0.36, 0.39, 0.43), solid=True)
        for s in (-1, 1):
            _geom(world, f"{tray}_wx{s}", "box", (0.003, hy, 0.009), (x + s * hx, y, TABLE_Z + 0.009), tint, solid=True)
            _geom(world, f"{tray}_wy{s}", "box", (hx, 0.003, 0.009), (x, y + s * hy, TABLE_Z + 0.009), tint, solid=True)
    # Signal light beside the robot.
    _geom(world, "lamp_pole", "cylinder", (0.012, 0.55), (-0.45, 0.50, 0.55), steel, solid=False)
    for level, lamp in enumerate(("green", "amber", "red")):
        _geom(world, f"lamp_{lamp}", "cylinder", (0.032, 0.032), (-0.45, 0.50, 1.13 + 0.068 * level), LAMPS[lamp], solid=False)


def _add_person(world: ET.Element) -> None:
    """A simple standing figure who watches the cell. Visual only, no contact."""
    person = ET.SubElement(world, "body", {"name": "observer", "pos": "0.22 1.12 0", "euler": "0 0 -1.8"})
    skin, coat, trousers, helmet = (0.80, 0.62, 0.50), (0.93, 0.50, 0.12), (0.16, 0.19, 0.27), (0.95, 0.95, 0.92)

    def limb(name: str, start: tuple, end: tuple, radius: float, rgb: tuple) -> None:
        line = " ".join(map(str, (*start, *end)))
        ET.SubElement(
            person,
            "geom",
            {"name": f"observer_{name}", "type": "capsule", "fromto": line, "size": str(radius), "group": "1",
             "contype": "0", "conaffinity": "0", "rgba": " ".join(map(str, (*rgb, 1.0)))},
        )  # fmt: skip

    for side in (-1, 1):
        limb(f"leg{side}", (0, side * 0.09, 0.10), (0, side * 0.09, 0.82), 0.072, trousers)
        limb(f"shoe{side}", (-0.02, side * 0.09, 0.04), (0.13, side * 0.09, 0.04), 0.042, (0.08, 0.08, 0.09))
        # Arms folded behind the back: nothing left to do but watch.
        limb(f"arm{side}", (0, side * 0.23, 1.36), (-0.06, side * 0.25, 1.10), 0.046, coat)
        limb(f"forearm{side}", (-0.06, side * 0.25, 1.10), (-0.19, side * 0.04, 0.98), 0.040, coat)
    limb("torso", (0, -0.09, 1.00), (0, -0.09, 1.32), 0.115, coat)
    limb("torso2", (0, 0.09, 1.00), (0, 0.09, 1.32), 0.115, coat)
    limb("neck", (0, 0, 1.40), (0, 0, 1.52), 0.048, skin)
    limb("head", (0.01, 0, 1.59), (0.01, 0, 1.64), 0.092, skin)
    limb("helmet", (0, 0, 1.69), (0, 0, 1.70), 0.108, helmet)


class CellTask(Lift):
    """Several identical parts instead of one cube; ProductionCell moves them."""

    def _load_model(self) -> None:
        super(Lift, self)._load_model()
        offset = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(offset)
        arena = TableArena(self.table_full_size, self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        _add_fixtures(arena.worldbody)
        _add_person(arena.worldbody)
        half = [PART_HALF] * 3
        self.parts = [BoxObject(name=f"part{i}", size=half, rgba=[1, 1, 1, 1]) for i in range(N_PARTS)]
        self.cube = self.parts[0]
        self.model = ManipulationTask(arena, [robot.robot_model for robot in self.robots], self.parts)

    def _setup_observables(self) -> dict:
        observables = super()._setup_observables()
        for part in self.parts:
            body = self.sim.model.body_name2id(part.root_body)

            @sensor(modality="object")
            def position(obs_cache: dict, body: int = body) -> np.ndarray:
                return np.array(self.sim.data.body_xpos[body])

            @sensor(modality="object")
            def quaternion(obs_cache: dict, body: int = body) -> np.ndarray:
                return np.roll(self.sim.data.body_xquat[body], -1)  # wxyz -> xyzw

            for name, function in ((f"{part.name}_pos", position), (f"{part.name}_quat", quaternion)):
                observables[name] = Observable(name=name, sensor=function, sampling_rate=self.control_freq)
        return observables

    def _reset_internal(self) -> None:
        super(Lift, self)._reset_internal()
        for index, part in enumerate(self.parts):  # out of sight until delivered
            self.sim.data.set_joint_qpos(part.joints[0], [4.0 + index, 0, 1, 1, 0, 0, 0])


# robosuite registers environments by class name
CellTask.__name__ = "ProductionCell"
from robosuite.environments.base import REGISTERED_ENVS  # noqa: E402

REGISTERED_ENVS["ProductionCell"] = CellTask


class ProductionCell(TaskEnv):
    """Adds part handling (belt, hiding, colours) and the signal light to TaskEnv."""

    def __init__(self, config: EnvConfig) -> None:
        super().__init__(config)
        model = self.mj_model
        self._geoms = [[g for g in range(model.ngeom) if model.geom(g).name.startswith(f"part{i}_g")] for i in range(N_PARTS)]
        self._qpos = [int(model.joint(f"part{i}_joint0").qposadr[0]) for i in range(N_PARTS)]
        self._dof = [int(model.joint(f"part{i}_joint0").dofadr[0]) for i in range(N_PARTS)]
        self._contact = [[(int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in geoms] for geoms in self._geoms]
        self._belt: dict[int, float] = {}  # part -> x where it should stop
        self._hidden: set[int] = set()

    def reset(self, seed: int) -> Observation:
        obs = super().reset(seed)
        self._belt = {}
        for part in range(N_PARTS):
            self.hide(part)
        self.signal("green")
        return obs

    def step(self, action: np.ndarray):  # noqa: ANN201
        self._move_parts()
        return super().step(action)

    def hide(self, part: int) -> None:
        self._belt.pop(part, None)
        self._hidden.add(part)
        self._set_visible(part, None)

    def deliver(self, part: int, color: str, queue_place: int, stop: tuple[float, float], yaw: float) -> None:
        """Put a part on the belt, ``queue_place`` positions before the pick point."""
        self._hidden.discard(part)
        self._set_visible(part, color)
        x = stop[0] + queue_place * BELT_SPACING
        pose = [x, stop[1], TABLE_Z + PART_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.mj_data.qpos[self._qpos[part] : self._qpos[part] + 7] = pose
        self.mj_data.qvel[self._dof[part] : self._dof[part] + 6] = 0

    def advance(self, part: int) -> None:
        """Let the belt carry a part one position towards the robot."""
        self._belt[part] = float(self.mj_data.qpos[self._qpos[part]]) - BELT_SPACING

    @property
    def belt_moving(self) -> bool:
        return bool(self._belt)

    def signal(self, color: str) -> None:
        for lamp, rgb in LAMPS.items():
            shade = 1.0 if lamp == color else 0.22
            geom = self.mj_model.geom(f"lamp_{lamp}").id
            self.mj_model.geom_rgba[geom, :3] = np.array(rgb) * shade

    def _move_parts(self) -> None:
        travel = BELT_SPEED / self.config.control_freq
        for part, goal in list(self._belt.items()):
            start, dof = self._qpos[part], self._dof[part]
            self.mj_data.qpos[start] = max(goal, self.mj_data.qpos[start] - travel)
            self.mj_data.qvel[dof : dof + 6] = 0
            if self.mj_data.qpos[start] <= goal:
                del self._belt[part]
        for part in self._hidden:  # parked behind the wall, held against gravity
            self.mj_data.qpos[self._qpos[part] : self._qpos[part] + 7] = [4.0 + part, 0, 1, 1, 0, 0, 0]
            self.mj_data.qvel[self._dof[part] : self._dof[part] + 6] = 0

    def _set_visible(self, part: int, color: str | None) -> None:
        model = self.mj_model
        for geom, (contype, conaffinity) in zip(self._geoms[part], self._contact[part], strict=True):
            model.geom_rgba[geom] = (*COLORS[color], 1.0) if color else (0, 0, 0, 0)
            model.geom_contype[geom], model.geom_conaffinity[geom] = (contype, conaffinity) if color else (0, 0)
