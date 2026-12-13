"""The production cell: work orders, sorting, and giving up honestly."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from panda_imitation_learning.control.cell import CellConfig, CellController, Order
from panda_imitation_learning.control.scripted import ScriptedPickPolicy
from panda_imitation_learning.envs.cell import TRAY_CENTRES, TRAY_HALF, ProductionCell


class Idle:
    def reset(self) -> None: ...

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.zeros(7)


@pytest.mark.sim
def test_orders_are_filled_as_written_and_failures_are_counted() -> None:
    orders = (Order("a", {"left": {"red": 1}, "right": {"blue": 1}}), Order("b", {"left": {"blue": 1}, "right": {"red": 1}}))
    config = replace(CellConfig.load(), orders=orders)
    with ProductionCell(config.env) as cell:
        controller = CellController(cell, ScriptedPickPolicy(cell.position_scale, cell.rotation_scale), config, seed=100_000)
        while controller.tick():
            if controller.order_index == 0 and controller.order_done == 2:
                for part, result in enumerate(controller.report.parts):
                    distance = np.abs(controller._obs[f"part{part}_pos"][:2] - TRAY_CENTRES[result.tray])
                    if cell.mj_model.geom_rgba[cell._geoms[part][0], 3] > 0:
                        assert (distance < TRAY_HALF).all()
        delivered = Counter((p.order, p.color, p.tray) for p in controller.report.parts if p.placed)
        assert delivered == Counter([("a", "red", "left"), ("a", "blue", "right"), ("b", "blue", "left"), ("b", "red", "right")])

        hopeless = replace(config, orders=orders[:1], pick_timeout_s=0.5, max_attempts=2)
        controller = CellController(cell, Idle(), hopeless, seed=100_000)
        while controller.tick():
            pass
        assert controller.placed == 0 and controller.set_aside == 2
        assert [p.attempts for p in controller.report.parts] == [2, 2]


def test_every_configured_order_fits() -> None:
    assert len(CellConfig.load().orders) == 3
