"""Shared control: the robot works, and the operator takes over when it fails."""

from __future__ import annotations

import json
import time
from enum import Enum, auto

import glfw

from panda_imitation_learning.control.policy import Policy
from panda_imitation_learning.data.episode import Episode, EpisodeRecorder
from panda_imitation_learning.data.store import DemoStore
from panda_imitation_learning.envs.task_env import TaskEnv
from panda_imitation_learning.seeds import DEMO_SEEDS
from panda_imitation_learning.teleop.keyboard import MOTION_KEYS, KeyboardTeleop
from panda_imitation_learning.teleop.lesson import read_attempts

FIRST_SEED = DEMO_SEEDS[50_000]  # clear of the seeds used for plain demonstrations


class Control(Enum):
    ROBOT = auto()
    HUMAN = auto()
    REVIEW = auto()


class CorrectionSession:
    """Any movement key takes control from the robot; Tab hands it back.

    Only episodes the operator corrected can be kept. Every episode, also
    those the robot solved alone, is logged for the labour analysis. A failing
    robot cannot be skipped: the point is to show it what to do instead.
    """

    def __init__(self, env: TaskEnv, store: DemoStore, operator: KeyboardTeleop, policy: Policy) -> None:
        self._env, self._store, self._operator, self._policy = env, store, operator, policy
        self._log_path = store.path.with_suffix(".attempts.jsonl")
        self.kept = len(store.names())
        self.alone = sum(bool(a["robot_alone"]) for a in read_attempts(self._log_path))
        self._start_scene()

    def _start_scene(self) -> None:
        used = [int(str(a["seed"])) for a in read_attempts(self._log_path)]
        self._operator.reset()
        self._operator.release_all()
        self._policy.reset()
        self._obs = self._env.reset(max(used, default=FIRST_SEED - 1) + 1)
        self._recorder = EpisodeRecorder(self._env)
        self._started = time.perf_counter()
        self._human_steps = 0
        self.skip_refused = False
        self.episode: Episode | None = None
        self.control = Control.ROBOT
        self.new_scene = True

    @property
    def intervened(self) -> bool:
        return self._human_steps > 0

    def on_key(self, key: int, pressed: bool) -> None:
        if self.control is Control.REVIEW:
            if pressed and key in (glfw.KEY_Y, glfw.KEY_ENTER, glfw.KEY_N, glfw.KEY_BACKSPACE):
                self._close(keep=key in (glfw.KEY_Y, glfw.KEY_ENTER) and self.intervened)
            return
        if pressed and key == glfw.KEY_TAB and self.control is Control.HUMAN:
            self._operator.release_all()
            self._policy.reset()
            self.control = Control.ROBOT
            return
        if key in (glfw.KEY_ENTER, glfw.KEY_BACKSPACE) and not self.intervened:
            self.skip_refused = True
            return
        if pressed and key == glfw.KEY_ENTER:
            self._end("finished")
            return
        if pressed and self.control is Control.ROBOT and (key in MOTION_KEYS or key == glfw.KEY_SPACE):
            self.control = Control.HUMAN  # the hand stays as the robot had it
        self._operator.on_key(key, pressed)

    def tick(self, camera_azimuth_deg: float) -> None:
        """Advance one control period."""
        if self._operator.reset_requested:
            self._end("finished")
            self._close(keep=False)
            return
        if self.control is Control.REVIEW:
            return
        if self._operator.stopped:
            self._end("emergency_stop")
            return
        human = self.control is Control.HUMAN
        if human:
            action = self._operator.action(camera_azimuth_deg)
        else:
            action = self._policy.act(self._obs)
            self._operator.gripper_closed = bool(action[6] > 0)
        result = self._recorder.step(self._obs, action, human=human)
        self._human_steps += human
        self._obs = result.obs
        if result.solved or result.timeout:
            self._end("solved" if result.solved else "timeout")

    def _end(self, reason: str) -> None:
        if len(self._recorder) == 0:
            self._start_scene()
            return
        self.episode = self._recorder.finish(reason)
        self._operator.release_all()
        self.control = Control.REVIEW

    def _close(self, keep: bool) -> None:
        if self.episode is None:
            return
        if keep:
            self._store.append(self.episode)
            self.kept += 1
        robot_alone = self.episode.success and not self.intervened
        self.alone += robot_alone
        entry = {
            "seed": self._env.seed,
            "end_reason": self.episode.end_reason,
            "success": self.episode.success,
            "robot_alone": robot_alone,
            "kept": keep,
            "steps": len(self.episode),
            "human_steps": self._human_steps,
            "total_s": round(time.perf_counter() - self._started, 2),
        }
        with self._log_path.open("a") as file:
            file.write(json.dumps(entry) + "\n")
        self._start_scene()
