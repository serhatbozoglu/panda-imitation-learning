"""Turns key presses into robot actions. Knows nothing about windows or physics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import glfw
import numpy as np
import yaml

from panda_imitation_learning.paths import CONFIG_DIR

HELP_TEXT = (
    "W A S D   move\n"
    "R / F   up / down\n"
    "Q / E   turn hand\n"
    "Arrows   tilt hand\n"
    "Shift   slow, precise\n"
    "SPACE   gripper\n"
    "Backspace   new scene\n"
    "Esc   EMERGENCY STOP\n"
    "Mouse   camera    H   hide help"
)

# key -> (axis, sign): 0 right, 1 away from viewer, 2 up, 3 roll, 4 pitch, 5 yaw.
MOTION_KEYS = {
    glfw.KEY_D: (0, 1.0),
    glfw.KEY_A: (0, -1.0),
    glfw.KEY_W: (1, 1.0),
    glfw.KEY_S: (1, -1.0),
    glfw.KEY_R: (2, 1.0),
    glfw.KEY_F: (2, -1.0),
    glfw.KEY_RIGHT: (3, 1.0),
    glfw.KEY_LEFT: (3, -1.0),
    glfw.KEY_DOWN: (4, 1.0),
    glfw.KEY_UP: (4, -1.0),
    glfw.KEY_Q: (5, 1.0),
    glfw.KEY_E: (5, -1.0),
}
FINE_KEYS = {glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT}


@dataclass(frozen=True)
class TeleopConfig:
    """Operator-facing settings from ``configs/teleop.yaml``."""

    linear_speed: float
    angular_speed: float
    fine_factor: float
    smoothing: float
    cameras: dict[str, dict[str, Any]]  # initial view per task

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "teleop.yaml") -> TeleopConfig:
        return cls(**yaml.safe_load(path.read_text()))


class KeyboardTeleop:
    """Operator state: held keys, gripper, emergency stop, pending reset."""

    def __init__(self, config: TeleopConfig) -> None:
        self._config = config
        self._held: set[int] = set()
        self._motion = np.zeros(6)
        self.show_help = True
        self.reset()

    def reset(self) -> None:
        """Start an episode: hand open, no stop, nothing pending."""
        self.gripper_closed = False
        self.stopped = False
        self.reset_requested = False
        self._motion[:] = 0.0

    def on_key(self, key: int, pressed: bool) -> None:
        if not pressed:
            self._held.discard(key)
            return
        self._held.add(key)
        if key == glfw.KEY_ESCAPE:
            self.stopped = True
        elif key == glfw.KEY_ENTER:
            self.stopped = False
        elif key == glfw.KEY_BACKSPACE:
            self.reset_requested = True
        elif key == glfw.KEY_SPACE and not self.stopped:
            self.gripper_closed = not self.gripper_closed
        elif key == glfw.KEY_H:
            self.show_help = not self.show_help

    @property
    def engaged(self) -> bool:
        """Whether the operator is asking the robot to do something."""
        return self.gripper_closed or bool(self._held & MOTION_KEYS.keys())

    def release_all(self) -> None:
        """Forget held keys: a window without focus never hears their release."""
        self._held.clear()

    def action(self, camera_azimuth_deg: float) -> np.ndarray:
        """Return the 7-D action for this control step.

        Directions follow the camera, so W always moves away from the viewer.
        An emergency stop cuts motion immediately but keeps the grip, because
        opening the hand would drop whatever it holds.
        """
        gripper = 1.0 if self.gripper_closed else -1.0
        if self.stopped:
            self._motion[:] = 0.0
            return np.append(np.zeros(6), gripper)

        command = np.zeros(6)
        for key in self._held & MOTION_KEYS.keys():
            axis, sign = MOTION_KEYS[key]
            command[axis] += sign
        for part, speed in ((slice(0, 3), self._config.linear_speed), (slice(3, 6), self._config.angular_speed)):
            command[part] *= speed / max(1.0, float(np.linalg.norm(command[part])))
        if self._held & FINE_KEYS:
            command *= self._config.fine_factor
        self._motion += (1.0 - self._config.smoothing) * (command - self._motion)
        self._motion[np.abs(self._motion) < 1e-3] = 0.0

        azimuth = np.deg2rad(camera_azimuth_deg)
        away = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        to_world = np.column_stack([right, away, up])
        # Roll turns about the viewing direction, pitch about the screen's horizontal.
        rotation = np.column_stack([away, right, up])
        return np.concatenate([to_world @ self._motion[:3], rotation @ self._motion[3:], [gripper]])
