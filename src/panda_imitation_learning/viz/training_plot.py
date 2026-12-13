"""Live training chart: imitation error on seen and unseen demonstrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from panda_imitation_learning.training.bc import Metrics

SURFACE, GRID, AXIS = "#191919", "#303030", "#474747"
INK, MUTED = "#efefef", "#9c9c9c"
VIDEO_FPS = 15
TRAIN_COLOR, VALIDATION_COLOR = "#338ced", "#e76624"


class TrainingPlot:
    """Redraws as metrics arrive. ``live=False`` only prepares the saved image."""

    def __init__(self, subtitle: str, total_steps: int, live: bool = True, video_path: Path | None = None) -> None:
        self._live = live
        self._writer: Any = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = imageio.get_writer(video_path, fps=VIDEO_FPS, codec="libx264", quality=9)
        self._history: list[Metrics] = []
        self._figure, self._axes = plt.subplots(figsize=(12.8, 7.2), dpi=100, facecolor=SURFACE)
        axes = self._axes
        axes.set_facecolor(SURFACE)
        self._figure.subplots_adjust(left=0.09, right=0.84, top=0.82, bottom=0.12)
        self._figure.text(0.09, 0.93, "Learning from demonstration", color=INK, fontsize=17, weight="bold")
        self._figure.text(0.09, 0.88, subtitle, color=MUTED, fontsize=11)
        axes.set_xlim(0, total_steps)
        axes.set_yscale("log")
        axes.set_xlabel("Training step", color=MUTED)
        axes.set_ylabel("Imitation error (MSE, log scale)", color=MUTED)
        axes.grid(True, which="major", color=GRID, linewidth=0.8)
        axes.tick_params(which="both", colors=MUTED, length=0)
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes.yaxis.set_minor_formatter(NullFormatter())
        for side in ("top", "right", "left"):
            axes.spines[side].set_visible(False)
        axes.spines["bottom"].set_color(AXIS)
        (self._train,) = axes.plot([], [], color=TRAIN_COLOR, linewidth=2, label="Demonstrations it trains on")
        (self._validation,) = axes.plot([], [], color=VALIDATION_COLOR, linewidth=2, label="Held-out demonstrations")
        label = {"color": INK, "fontsize": 11, "va": "center", "xytext": (8, 0), "textcoords": "offset points"}
        self._train_label = axes.annotate("", (0, 1), annotation_clip=False, **label)
        self._validation_label = axes.annotate("", (0, 1), annotation_clip=False, **label)
        if live:
            self._figure.canvas.manager.set_window_title("PANDA IMITATION LEARNING - Training")
            plt.show(block=False)

    def update(self, metrics: Metrics) -> None:
        self._history.append(metrics)
        if self._live and plt.fignum_exists(self._figure.number):
            self._draw()
            self._figure.canvas.draw_idle()
            self._figure.canvas.flush_events()
        if self._writer is not None:
            self._draw()
            self._write_frame()

    def _draw(self) -> None:
        steps = [m.step for m in self._history]
        seen = [m.train_loss for m in self._history]
        unseen = [(m.step, m.validation_loss) for m in self._history if m.validation_loss is not None]
        self._train.set_data(steps, seen)
        self._train_label.xy = (steps[-1], seen[-1])
        self._train_label.set_text(f"{seen[-1]:.2g}")
        values = list(seen)
        if unseen:
            self._validation.set_data(*zip(*unseen, strict=True))
            self._validation_label.xy = unseen[-1]
            # Skip the second number while the two line ends would overlap.
            apart = abs(unseen[-1][1] / seen[-1]) > 1.25 or abs(unseen[-1][1] / seen[-1]) < 0.8
            self._validation_label.set_text(f"{unseen[-1][1]:.2g}" if apart else "")
            values += [value for _, value in unseen]
        self._axes.set_ylim(max(min(values) * 0.7, 1e-7), max(values) * 1.4)
        if unseen and self._axes.get_legend() is None:
            self._axes.legend(
                loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, frameon=False, labelcolor=INK, fontsize=11
            )

    def _write_frame(self, repeat: int = 1) -> None:
        self._figure.canvas.draw()
        frame = np.asarray(self._figure.canvas.buffer_rgba())[..., :3]
        height, width = (size // 16 * 16 for size in frame.shape[:2])
        for _ in range(repeat):
            self._writer.append_data(frame[:height, :width])

    def finish_video(self, hold_s: float = 3.0) -> None:
        """Hold the finished chart for a moment and close the video."""
        if self._writer is not None:
            self._write_frame(repeat=round(hold_s * VIDEO_FPS))
            self._writer.close()
            self._writer = None

    def save(self, path: Path) -> None:
        self._draw()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._figure.savefig(path, dpi=150, facecolor=SURFACE)

    def wait(self) -> None:
        """Keep the finished chart open until the user closes it."""
        if self._live and plt.fignum_exists(self._figure.number):
            plt.show(block=True)
