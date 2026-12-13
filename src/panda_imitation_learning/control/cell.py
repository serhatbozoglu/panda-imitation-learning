"""Runs the production cell from a list of work orders.

Who does what: *picking* is a policy (normally the one the human taught);
choosing the tray, carrying and placing are ordinary programmed steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from panda_imitation_learning.control.policy import Policy
from panda_imitation_learning.envs.cell import PART_HALF, SLOTS, TABLE_Z, TRAY_CENTRES, TRAY_HALF, ProductionCell
from panda_imitation_learning.envs.task_env import PROPRIO_KEYS, EnvConfig, Observation
from panda_imitation_learning.paths import CONFIG_DIR

OPEN, CLOSED = -1.0, 1.0
CARRY_Z = 0.96
SPEED = 0.8  # fraction of the controller's maximum step
LIFTED_Z = TABLE_Z + 0.04  # robosuite's own Lift criterion
HOLD_STEPS = 10


class Stage(Enum):
    WAIT = "Waiting for the belt"
    PICK = "Picking (learned from the human)"
    RAISE = "Carrying"
    CARRY = "Carrying "
    LOWER = "Placing"
    RELEASE = "Placing "
    LEAVE = "Returning"
    HOME = "Returning "
    SHIP = "Order complete"
    DONE = "All orders complete"


@dataclass(frozen=True)
class Order:
    name: str
    trays: dict[str, dict[str, int]]


@dataclass(frozen=True)
class CellConfig:
    env: EnvConfig
    pick_spread: float
    pick_timeout_s: float
    max_attempts: int
    orders: tuple[Order, ...]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "cell.yaml") -> CellConfig:
        raw: dict[str, Any] = yaml.safe_load(path.read_text())
        orders = tuple(Order(o["name"], {t: o.get(t, {}) for t in TRAY_CENTRES}) for o in raw.pop("orders"))
        config = cls(env=EnvConfig(**raw.pop("env")), orders=orders, **raw)
        for order in orders:
            counts = [sum(tray.values()) for tray in order.trays.values()]
            if not 0 < sum(counts) <= len(config.env.objects) or max(counts) > len(SLOTS):
                raise ValueError(f"order {order.name!r} does not fit the cell")
        return config


@dataclass
class PartResult:
    order: str
    color: str
    tray: str
    attempts: int = 0
    placed: bool = False
    cycle_s: float = 0.0


@dataclass
class CellReport:
    parts: list[PartResult] = field(default_factory=list)
    duration_s: float = 0.0
    collision_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CellController:
    """Call :meth:`tick` once per control period until it returns False."""

    def __init__(self, cell: ProductionCell, policy: Policy, config: CellConfig, seed: int) -> None:
        self.cell, self.policy, self.config = cell, policy, config
        self.report = CellReport()
        self._rng = np.random.default_rng(seed)
        self._obs = cell.reset(seed)
        # Every pick starts from the posture in which the lessons started: a policy
        # meets a hand turned exactly vertical as an unfamiliar situation.
        self._home = self._obs["robot0_eef_pos"].copy()
        self._home_rotation = Rotation.from_quat(self._obs["robot0_eef_quat_site"])
        self.stage = Stage.HOME
        self._steps = 0
        self.order_index = -1
        self._next_order()

    # -- what the observer sees --------------------------------------------
    @property
    def order(self) -> Order:
        return self.config.orders[self.order_index]

    @property
    def placed(self) -> int:
        return sum(p.placed for p in self.report.parts)

    @property
    def set_aside(self) -> int:
        """Parts the robot gave up on: a person has to deal with them."""
        return sum(not p.placed for p in self.report.parts)

    @property
    def order_done(self) -> int:
        return self._current

    @property
    def order_size(self) -> int:
        return len(self._queue)

    # -- loop ----------------------------------------------------------------
    def tick(self) -> bool:
        if self.stage is Stage.DONE:
            return False
        action = self._act()
        result = self.cell.step(action)
        self._obs = result.obs
        self._steps += 1
        self._stage_steps += 1
        self.report.collision_steps += result.collision
        self.report.duration_s = self._steps / self.cell.config.control_freq
        return True

    def _next_order(self) -> None:
        for part in range(len(self.config.env.objects)):
            self.cell.hide(part)
        self._fill = dict.fromkeys(TRAY_CENTRES, 0)
        self._current = 0
        self._queue: list[str] = []
        if self.order_index + 1 == len(self.config.orders):
            self._go(Stage.DONE)
            return
        self.order_index += 1
        self._need = {tray: dict(colors) for tray, colors in self.order.trays.items()}
        colors = [c for tray in self._need.values() for c, count in tray.items() for _ in range(count)]
        self._queue = [str(c) for c in self._rng.permutation(colors)]
        for place, color in enumerate(self._queue):
            stop = self._rng.uniform(-self.config.pick_spread, self.config.pick_spread, size=2)
            yaw = self._rng.uniform(-np.pi, np.pi)
            self.cell.deliver(place, color, place + 1, (float(stop[0]), float(stop[1])), float(yaw))
        self._obs = self.cell.step(self._move(self._home, OPEN)).obs  # refresh the part positions
        self._steps += 1
        self._start_part()

    def _start_part(self) -> None:
        color = self._queue[self._current]
        tray = next(t for t, need in self._need.items() if need.get(color, 0) > 0)
        self._need[tray][color] -= 1
        self._part = PartResult(self.order.name, color, tray)
        self._part_started = self._steps
        for part in range(self._current, len(self._queue)):
            self.cell.advance(part)
        self._go(Stage.WAIT)

    def _finish_part(self, placed: bool) -> None:
        self._part.placed = placed
        self._part.cycle_s = (self._steps - self._part_started) / self.cell.config.control_freq
        self.report.parts.append(self._part)
        if placed:
            self._fill[self._part.tray] += 1
        else:
            self.cell.hide(self._current)
            self.cell.signal("red")
        self._current += 1

    def _go(self, stage: Stage) -> None:
        self.stage = stage
        self._stage_steps = 0
        self._held = 0

    def _act(self) -> np.ndarray:
        eef = self._obs["robot0_eef_pos"]
        item = self._obs[f"part{min(self._current, len(self._queue) - 1)}_pos"]
        up = np.array([0.0, 0.0, 1.0])

        if self.stage is Stage.WAIT:
            if not self.cell.belt_moving and self._stage_steps > 2:
                self._begin_pick()
            return self._move(self._home, OPEN)

        if self.stage is Stage.PICK:
            self._held = self._held + 1 if item[2] > LIFTED_Z else 0
            if self._held >= HOLD_STEPS:
                self._go(Stage.RAISE)
                return self._move(np.array([eef[0], eef[1], CARRY_Z]), CLOSED)
            if self._stage_steps >= self.config.pick_timeout_s * self.cell.config.control_freq:
                return self._give_up()
            return self.policy.act(self._pick_obs())

        if self.stage in (Stage.RAISE, Stage.CARRY, Stage.LOWER) and np.linalg.norm(item - eef) > 0.06:
            return self._give_up()  # the part slipped out of the hand

        x, y = TRAY_CENTRES[self._part.tray]
        dx, dy = SLOTS[min(self._fill[self._part.tray], len(SLOTS) - 1)]
        slot = np.array([x + dx, y + dy, TABLE_Z + 0.002 + PART_HALF])
        offset = eef - item  # wherever the part sits in the fingers, the part ends up in the slot
        if self.stage is Stage.RAISE:
            goal = np.array([eef[0], eef[1], CARRY_Z])
            if abs(eef[2] - CARRY_Z) < 0.02:
                self._go(Stage.CARRY)
            return self._move(goal, CLOSED)
        if self.stage is Stage.CARRY:
            goal = np.array([slot[0] + offset[0], slot[1] + offset[1], CARRY_Z])
            if np.linalg.norm(goal - eef) < 0.008:
                self._go(Stage.LOWER)
            return self._move(goal, CLOSED)
        if self.stage is Stage.LOWER:
            goal = slot + offset + 0.004 * up
            if np.linalg.norm(goal - eef) < 0.008 or self._stage_steps > 80:
                self._go(Stage.RELEASE)
            return self._move(goal, CLOSED)
        if self.stage is Stage.RELEASE:
            if self._stage_steps >= 8:
                self._go(Stage.LEAVE)
            return self._move(eef, OPEN)
        if self.stage is Stage.LEAVE:
            if eef[2] > CARRY_Z - 0.03:
                if self._returning_from_tray:
                    self._finish_part(self._in_tray(item))
                self._go(Stage.HOME)
            return self._move(np.array([eef[0], eef[1], CARRY_Z]), OPEN)
        if self.stage is Stage.HOME:
            if np.linalg.norm(self._home - eef) < 0.015 and np.linalg.norm(self._rotation_error()) < 0.05:
                if not self._returning_from_tray:
                    self._begin_pick()
                elif self._current < len(self._queue):
                    self._start_part()
                else:
                    self._go(Stage.SHIP)
            return self._move(self._home, OPEN)
        if self._stage_steps > 1.5 * self.cell.config.control_freq:  # SHIP
            self._next_order()
        return self._move(self._home, OPEN)

    def _begin_pick(self) -> None:
        self._part.attempts += 1
        self._returning_from_tray = True
        self.policy.reset()
        self.cell.signal("green" if self._part.attempts == 1 else "amber")
        self._go(Stage.PICK)

    def _give_up(self) -> np.ndarray:
        """Back off and try again, or leave the part to the human."""
        self._returning_from_tray = False
        self.cell.signal("amber")
        if self._part.attempts >= self.config.max_attempts:
            self._finish_part(False)
            self._returning_from_tray = True
            self._go(Stage.HOME)
        else:
            self._go(Stage.LEAVE)
        return self._move(self._obs["robot0_eef_pos"], OPEN)

    def _in_tray(self, item: np.ndarray) -> bool:
        centre = np.array(TRAY_CENTRES[self._part.tray])
        inside = np.abs(item[:2] - centre) < np.array(TRAY_HALF)
        return bool(inside.all() and item[2] < TABLE_Z + 0.04)

    def _pick_obs(self) -> Observation:
        obs = {key: self._obs[key] for key in PROPRIO_KEYS}
        obs["object_pos"] = self._obs[f"part{self._current}_pos"]
        obs["object_quat"] = self._obs[f"part{self._current}_quat"]
        return obs

    def _move(self, goal: np.ndarray, gripper: float) -> np.ndarray:
        velocity = (goal - self._obs["robot0_eef_pos"]) / self.cell.position_scale
        speed = float(np.linalg.norm(velocity))
        action = np.zeros(7)
        action[:3] = velocity * min(1.0, SPEED / max(speed, 1e-9))
        action[3:6] = np.clip(self._rotation_error() / self.cell.rotation_scale, -0.5, 0.5)
        action[6] = gripper
        return action

    def _rotation_error(self) -> np.ndarray:
        """Towards the lesson start orientation, or straight down while handling a part."""
        if self.stage in (Stage.WAIT, Stage.HOME, Stage.SHIP):
            desired = self._home_rotation
        else:  # fingers opening along world x, so that parts stand square in the tray
            desired = Rotation.from_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        return (desired * Rotation.from_quat(self._obs["robot0_eef_quat_site"]).inv()).as_rotvec()
