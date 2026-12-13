"""The teaching procedure: wait, record a demonstration, let the operator judge it."""

from __future__ import annotations

import json
import time
from enum import Enum, auto
from pathlib import Path

import glfw

from panda_imitation_learning.data.episode import Episode, EpisodeRecorder
from panda_imitation_learning.data.store import DemoStore
from panda_imitation_learning.envs.task_env import StepResult, TaskEnv
from panda_imitation_learning.seeds import DEMO_SEEDS
from panda_imitation_learning.teleop.keyboard import KeyboardTeleop


class Stage(Enum):
    READY = auto()  # scene is frozen until the operator's first key
    RECORDING = auto()
    REVIEW = auto()  # attempt is over: keep or discard


class Lesson:
    """Runs attempts one after another, each on a new scene.

    Every attempt, kept or not, is written to ``<dataset>.attempts.jsonl``:
    discarded attempts cost human time too, and hiding them would flatter
    the labour analysis.
    """

    def __init__(self, env: TaskEnv, store: DemoStore, operator: KeyboardTeleop) -> None:
        self._env = env
        self._store = store
        self._operator = operator
        self._log_path = store.path.with_suffix(".attempts.jsonl")
        self.kept = len(store.names())
        self.message = ""
        self._start_scene()

    def _start_scene(self) -> None:
        self._operator.reset()
        self._operator.release_all()
        self._obs = self._env.reset(self._next_seed())
        self._recorder: EpisodeRecorder | None = None
        self._shown_at = time.perf_counter()
        self._thinking_s = 0.0
        self.episode: Episode | None = None
        self.result: StepResult | None = None
        self.stage = Stage.READY
        self.new_scene = True  # the window should not interpolate across the reset

    def _next_seed(self) -> int:
        used = [self._store.read_seed(name) for name in self._store.names()]
        used += [entry["seed"] for entry in read_attempts(self._log_path)]
        return DEMO_SEEDS[max(used, default=-1) + 1]

    def on_key(self, key: int, pressed: bool) -> None:
        """Handle review keys; pass everything else on to the robot controls."""
        if self.stage is Stage.REVIEW:
            if pressed and key == glfw.KEY_Y:
                self._close_attempt(keep=True)
            elif pressed and key in (glfw.KEY_N, glfw.KEY_BACKSPACE):
                self._close_attempt(keep=False)
            elif not pressed or key == glfw.KEY_H:
                self._operator.on_key(key, pressed)
            return
        if pressed and key == glfw.KEY_ENTER and self.stage is Stage.RECORDING:
            self._end("finished")
            return
        self._operator.on_key(key, pressed)

    def tick(self, camera_azimuth_deg: float) -> None:
        """Advance one control period."""
        operator = self._operator
        if operator.reset_requested:
            if self.stage is Stage.RECORDING:
                self._end("finished")
                self._close_attempt(keep=False)
            else:
                self._log("skipped", keep=False)
                self._start_scene()
            return
        if self.stage is Stage.READY:
            if operator.stopped:
                operator.stopped = False
            if not operator.engaged:
                return
            self._thinking_s = time.perf_counter() - self._shown_at
            self._recorder = EpisodeRecorder(self._env)
            self.stage = Stage.RECORDING
        if self.stage is Stage.RECORDING:
            assert self._recorder is not None
            if operator.stopped:
                self._end("emergency_stop")
                return
            self.result = self._recorder.step(self._obs, operator.action(camera_azimuth_deg))
            self._obs = self.result.obs
            if self.result.solved:
                self._end("solved")
            elif self.result.timeout:
                self._end("timeout")

    def _end(self, reason: str) -> None:
        if self._recorder is None or len(self._recorder) == 0:
            self._start_scene()
            return
        self.episode = self._recorder.finish(reason)
        self._operator.release_all()
        self.stage = Stage.REVIEW

    def _close_attempt(self, keep: bool) -> None:
        if self.episode is None:
            return
        if keep:
            name = self._store.append(self.episode)
            self.kept += 1
            self.message = f"Saved {name}"
        else:
            self.message = "Discarded"
        self._log(self.episode.end_reason, keep)
        self._start_scene()

    def _log(self, reason: str, keep: bool) -> None:
        episode = self.episode
        entry = {
            "seed": self._env.seed,
            "end_reason": reason,
            "success": bool(episode and episode.success),
            "kept": keep,
            "steps": len(episode) if episode else 0,
            "thinking_s": round(self._thinking_s, 2),
            "recording_s": round(float(episode.wall_times[-1]), 2) if episode else 0.0,
            "total_s": round(time.perf_counter() - self._shown_at, 2),
        }
        with self._log_path.open("a") as file:
            file.write(json.dumps(entry) + "\n")


def read_attempts(path: Path) -> list[dict[str, object]]:
    """Read an attempt log; a missing file means no attempts yet."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]
