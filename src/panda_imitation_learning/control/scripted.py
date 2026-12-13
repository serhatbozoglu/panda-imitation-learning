"""Classical programmed controller: a state machine over Cartesian waypoints.

Sensor access: the simulator's exact object pose (privileged), the same
information the state-based learned policy receives.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from scipy.spatial.transform import Rotation

OPEN, CLOSED = -1.0, 1.0


class Phase(Enum):
    APPROACH = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSFER = auto()
    LOWER = auto()
    RELEASE = auto()
    RETREAT = auto()


@dataclass(frozen=True)
class ScriptedGains:
    """Tunable constants (metres, control steps)."""

    position_gain: float = 1.0
    max_speed: float = 0.6  # fraction of the controller's maximum step
    tolerance: float = 0.01
    place_tolerance: float = 0.03  # the target compartment is far wider than this
    hover_height: float = 0.10
    travel_height: float = 1.00  # world z: clears the bin walls, stays within the arm's reach
    lift_height: float = 0.12
    # The compartment's centre is beyond the Panda's reach with a vertical hand,
    # so aim for a point inside it that is closer to the robot base.
    place_offset: tuple[float, float, float] = (-0.05, -0.06, 0.0)
    release_height: float = 0.07  # above the target floor
    grasp_steps: int = 8
    release_steps: int = 6


class ScriptedPickPolicy:
    """Pick an object; place it if the observation contains ``target_pos``."""

    def __init__(
        self,
        position_scale: float,
        rotation_scale: float,
        align_yaw: bool = True,
        gains: ScriptedGains | None = None,
    ) -> None:
        self._position_scale = position_scale
        self._rotation_scale = rotation_scale
        self._align_yaw = align_yaw
        self._gains = gains or ScriptedGains()
        self.reset()

    def reset(self) -> None:
        self.phase = Phase.APPROACH
        self._steps_in_phase = 0
        self._grasp_point = np.zeros(3)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        eef, obj = obs["robot0_eef_pos"], obs["object_pos"]
        target, gripper = self._waypoint(obs, obj)
        placing = self.phase in (Phase.TRANSFER, Phase.LOWER)
        tolerance = self._gains.place_tolerance if placing else self._gains.tolerance
        reached = bool(np.linalg.norm(target - eef) < tolerance)
        self._advance(reached, obs, obj)

        action = np.zeros(7)
        velocity = self._gains.position_gain * (target - eef) / self._position_scale
        speed = np.linalg.norm(velocity)
        if speed > self._gains.max_speed:
            velocity *= self._gains.max_speed / speed
        action[:3] = velocity
        action[3:6] = np.clip(self._rotation_error(obs) / self._rotation_scale, -0.5, 0.5)
        action[6] = gripper
        return action

    def _waypoint(self, obs: dict[str, np.ndarray], obj: np.ndarray) -> tuple[np.ndarray, float]:
        g, p = self._gains, self._grasp_point
        up = np.array([0.0, 0.0, 1.0])
        if self.phase is Phase.APPROACH:
            return obj + g.hover_height * up, OPEN
        if self.phase is Phase.DESCEND:
            return obj, OPEN
        if self.phase is Phase.GRASP:
            return p, CLOSED
        if self.phase is Phase.LIFT:
            z = g.travel_height if "target_pos" in obs else p[2] + g.lift_height
            return np.array([p[0], p[1], z]), CLOSED
        goal = obs["target_pos"] + np.asarray(g.place_offset)
        if self.phase is Phase.TRANSFER:
            return np.array([goal[0], goal[1], g.travel_height]), CLOSED
        if self.phase is Phase.LOWER:
            return goal + g.release_height * up, CLOSED
        if self.phase is Phase.RELEASE:
            return goal + g.release_height * up, OPEN
        return np.array([goal[0], goal[1], g.travel_height]), OPEN

    def _advance(self, reached: bool, obs: dict[str, np.ndarray], obj: np.ndarray) -> None:
        self._steps_in_phase += 1
        following = {
            Phase.APPROACH: (reached and self._yaw_aligned(obs), Phase.DESCEND),
            Phase.DESCEND: (reached, Phase.GRASP),
            Phase.GRASP: (self._steps_in_phase >= self._gains.grasp_steps, Phase.LIFT),
            Phase.LIFT: (reached and "target_pos" in obs, Phase.TRANSFER),
            Phase.TRANSFER: (reached, Phase.LOWER),
            Phase.LOWER: (reached, Phase.RELEASE),
            Phase.RELEASE: (self._steps_in_phase >= self._gains.release_steps, Phase.RETREAT),
            Phase.RETREAT: (False, Phase.RETREAT),
        }
        done, next_phase = following[self.phase]
        if done:
            if next_phase is Phase.GRASP:
                self._grasp_point = obj.copy()
            self.phase = next_phase
            self._steps_in_phase = 0

    def _yaw_aligned(self, obs: dict[str, np.ndarray]) -> bool:
        return bool(np.linalg.norm(self._rotation_error(obs)) < 0.1)

    def _rotation_error(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """World-frame rotation vector to a downward hand aligned with the object."""
        hand = Rotation.from_quat(obs["robot0_eef_quat_site"])
        finger_axis = hand.as_matrix()[:, 1]
        hand_yaw = np.arctan2(finger_axis[1], finger_axis[0])
        yaw = hand_yaw  # by default keep the current yaw
        if self._align_yaw and self.phase in (Phase.APPROACH, Phase.DESCEND):
            object_x = Rotation.from_quat(obs["object_quat"]).as_matrix()[:, 0]
            object_yaw = np.arctan2(object_x[1], object_x[0])
            # A cube looks the same every 90 degrees: take the shortest turn.
            quarter = np.pi / 2
            yaw = hand_yaw + (object_yaw - hand_yaw + quarter / 2) % quarter - quarter / 2
        y_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        z_axis = np.array([0.0, 0.0, -1.0])
        desired = np.column_stack([np.cross(y_axis, z_axis), y_axis, z_axis])
        return (Rotation.from_matrix(desired) * hand.inv()).as_rotvec()
