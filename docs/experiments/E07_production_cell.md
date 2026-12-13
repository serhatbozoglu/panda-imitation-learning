# E07 - Production cell: one taught skill, three work orders

2026-12-13, simulation only. `configs/cell.yaml`, 18 parts per run (sort by colour, two kits, rush order).

**Division of work:** picking is the learned policy (50 lessons + 20 corrections). Tray choice, carrying, placing and returning are programmed, also in the baseline. A part may be tried three times (20 s each), then it is set aside for the human.

Test seeds 200002-200006, 5 runs = 90 parts per controller:

| Picking | Placed | At the first attempt | Parts/min (simulated) |
|---|---|---|---|
| Learned, seeds 0/1/2 | 90, 90, 90 | 89, 83, 81 | 4.6, 3.7, 3.5 |
| Programmed | 90 | 90 | 6.8 |

**Development note:** seeds 200000-200001 were used while building. The first version returned the hand to exactly vertical before each pick, a posture absent from the lessons; uncorrected policies then almost never picked at the first attempt. Returning to the lesson start posture fixed it. On those two runs the uncorrected policies placed 34, 32, 32 of 36 and the corrected ones 36, 34, 35.

**Limits:** identical cubes in three colours, exact poses from the simulator, parts within the taught 6 x 6 cm area, belt driven kinematically. Changing the order changes the tray rule, not the skill; new part shapes were not tested. No human baseline in the cell.
