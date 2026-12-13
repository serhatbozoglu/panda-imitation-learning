"""Live simulation window: main camera, wrist-camera inset, text overlay, video.

Drawn with MuJoCo's own renderer in a GLFW window. Unlike a global keyboard
hook, GLFW only receives keys while this window is focused, and it reports
key releases, which smooth teleoperation needs.

Mouse: left drag rotates, right drag (or Shift + left drag) pans, the wheel
zooms, and a double click restores the initial view.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import glfw
import imageio.v2 as imageio
import mujoco
import numpy as np

from panda_imitation_learning.envs.task_env import TaskEnv

logger = logging.getLogger(__name__)

TOP_LEFT = mujoco.mjtGridPos.mjGRID_TOPLEFT
BOTTOM_LEFT = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT
DOUBLE_CLICK_S = 0.3


class SimWindow:
    """Shows a :class:`TaskEnv` in real time, interpolating between control steps."""

    def __init__(
        self,
        env: TaskEnv,
        title: str = "PANDA IMITATION LEARNING",
        size: tuple[int, int] = (1280, 720),
        camera: str | None = None,
        inset_camera: str | None = "robot0_eye_in_hand",
        frames_per_step: int = 3,
        video_path: Path | None = None,
        labels: bool = True,
    ) -> None:
        if not glfw.init():
            raise RuntimeError("GLFW could not open a display; is DISPLAY set?")
        self._env = env
        self._frames = frames_per_step
        self._labels = labels  # False: a clean picture without any text
        self._period = 1.0 / env.config.control_freq
        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)  # video frames need a constant size
        self.handle = glfw.create_window(*size, title, None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("could not create the simulation window")
        glfw.make_context_current(self.handle)
        glfw.swap_interval(0)  # pacing is done here, not by the display

        model = env.mj_model
        self._draw_data = mujoco.MjData(model)  # scratch copy: drawing never touches the simulation
        self._scene = mujoco.MjvScene(model, maxgeom=5000)
        # Separate scene: mouse motion is scaled by the last camera drawn in ``_scene``.
        self._inset_scene = mujoco.MjvScene(model, maxgeom=5000)
        self._context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self._options = mujoco.MjvOption()
        self._options.geomgroup[0] = 0  # hide robosuite's collision meshes
        self._options.sitegroup[:] = 0
        self.camera = self._fixed_camera(camera) if camera else self._overview_camera()
        self._initial_camera = copy.copy(self.camera)
        self.camera_moved = False  # True once the user has taken over the view
        self.on_key: Callable[[int, bool], None] | None = None  # (GLFW key, pressed)
        self.on_focus_lost: Callable[[], None] | None = None
        glfw.set_key_callback(self.handle, self._on_key)
        glfw.set_window_focus_callback(self.handle, self._on_focus)
        self._cursor = (0.0, 0.0)
        self._last_click = 0.0
        glfw.set_cursor_pos_callback(self.handle, self._on_cursor)
        glfw.set_mouse_button_callback(self.handle, self._on_button)
        glfw.set_scroll_callback(self.handle, self._on_scroll)
        self._inset = self._fixed_camera(inset_camera) if inset_camera else None
        self._previous_qpos = env.mj_data.qpos.copy()
        self._deadline = time.perf_counter()
        self._writer: Any = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            fps = env.config.control_freq * frames_per_step
            self._writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
            logger.info("recording video to %s", video_path)

    @property
    def should_close(self) -> bool:
        return bool(glfw.window_should_close(self.handle))

    def snap(self) -> None:
        """Skip interpolation after a reset, so the robot does not appear to fly."""
        self._previous_qpos = self._env.mj_data.qpos.copy()
        self._deadline = time.perf_counter()

    def show(self, status: str = "", help_text: str = "") -> None:
        """Draw one control period in real time. Call once per ``env.step``."""
        model = self._env.mj_model
        qpos = self._env.mj_data.qpos.copy()
        delta = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, delta, 1.0, self._previous_qpos, qpos)
        now = time.perf_counter()
        if now - self._deadline > self._period:  # fell behind: do not try to catch up
            self._deadline = now
        for frame in range(1, self._frames + 1):
            blended = self._previous_qpos.copy()
            mujoco.mj_integratePos(model, blended, delta, frame / self._frames)
            self._draw(blended, status, help_text)
            self._deadline += self._period / self._frames
            time.sleep(max(0.0, self._deadline - time.perf_counter()))
        self._previous_qpos = qpos

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self.handle:
            self._context.free()
            glfw.destroy_window(self.handle)
            self.handle = None
            glfw.terminate()

    def __enter__(self) -> SimWindow:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- input -----------------------------------------------------------
    def _on_key(self, window: Any, key: int, scancode: int, action: int, mods: int) -> None:
        if self.on_key is not None and action != glfw.REPEAT:
            self.on_key(key, action == glfw.PRESS)

    def _on_focus(self, window: Any, focused: int) -> None:
        if not focused and self.on_focus_lost is not None:
            self.on_focus_lost()

    def _on_cursor(self, window: Any, x: float, y: float) -> None:
        dx, dy = x - self._cursor[0], y - self._cursor[1]
        self._cursor = (x, y)
        left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
        if right or (left and shift):
            self.move_camera(mujoco.mjtMouse.mjMOUSE_MOVE_V, dx, dy)
        elif left:
            self.move_camera(mujoco.mjtMouse.mjMOUSE_ROTATE_V, dx, 0.0)
            self.move_camera(mujoco.mjtMouse.mjMOUSE_ROTATE_V, 0.0, dy)

    def _on_button(self, window: Any, button: int, action: int, mods: int) -> None:
        self._cursor = glfw.get_cursor_pos(window)
        if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS:
            return
        now = time.perf_counter()
        if now - self._last_click < DOUBLE_CLICK_S:
            self.reset_camera()
        self._last_click = now

    def _on_scroll(self, window: Any, dx: float, dy: float) -> None:
        self.move_camera(mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, 0.05 * dy * self._height())

    def _height(self) -> int:
        return max(1, glfw.get_window_size(self.handle)[1])

    def move_camera(self, motion: mujoco.mjtMouse, dx: float, dy: float) -> None:
        """Move a free camera by a cursor displacement in pixels."""
        if self.camera.type != mujoco.mjtCamera.mjCAMERA_FREE or (dx == 0 and dy == 0):
            return
        height = self._height()
        mujoco.mjv_moveCamera(self._env.mj_model, motion, dx / height, dy / height, self._scene, self.camera)
        self.camera_moved = True

    def set_view(self, lookat: Sequence[float], distance: float, azimuth: float, elevation: float) -> None:
        """Place the free camera and make this its initial view."""
        self.camera.lookat[:] = lookat
        self.camera.distance = distance
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self._initial_camera = copy.copy(self.camera)
        self.camera_moved = False

    def reset_camera(self) -> None:
        """Return to the initial view."""
        self.camera.lookat[:] = self._initial_camera.lookat
        for name in ("distance", "azimuth", "elevation"):
            setattr(self.camera, name, getattr(self._initial_camera, name))
        self.camera_moved = False

    # -- internals -------------------------------------------------------
    def _fixed_camera(self, name: str) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = self._env.mj_model.camera(name).id
        return camera

    def _overview_camera(self) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = (-0.1, 0.0, 1.0)
        camera.distance = 1.9
        camera.azimuth = 145.0
        camera.elevation = -22.0
        return camera

    def _draw(self, qpos: np.ndarray, status: str, help_text: str) -> None:
        model, data = self._env.mj_model, self._draw_data
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)

        glfw.make_context_current(self.handle)
        width, height = glfw.get_framebuffer_size(self.handle)
        full = mujoco.MjrRect(0, 0, width, height)
        self._render(full, self.camera, self._scene)
        if self._inset is not None:
            side = height // 3
            margin = height // 60
            self._render(mujoco.MjrRect(width - side - margin, margin, side, side), self._inset, self._inset_scene)
        font = mujoco.mjtFont.mjFONT_NORMAL
        if status and self._labels:
            mujoco.mjr_overlay(font, TOP_LEFT, full, status, None, self._context)
        if help_text and self._labels:
            mujoco.mjr_overlay(font, BOTTOM_LEFT, full, help_text, None, self._context)
        if self._writer is not None:
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(pixels, None, full, self._context)
            self._writer.append_data(pixels[::-1])
        glfw.swap_buffers(self.handle)
        glfw.poll_events()

    def _render(self, viewport: mujoco.MjrRect, camera: mujoco.MjvCamera, scene: mujoco.MjvScene) -> None:
        mujoco.mjv_updateScene(
            self._env.mj_model,
            self._draw_data,
            self._options,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL.value,
            scene,
        )
        mujoco.mjr_render(viewport, scene, self._context)
