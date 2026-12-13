# E05 - Learning from takeovers, Lift in a wider area

2026-12-13, simulation only. Cube within +-22 cm of the table centre instead of +-3 cm (see E03).

**Data:** 20 takeovers, all solved and valid, 5006 human steps (4.2 min), collected over 32 scenes with policy seed 0; it solved the other 12 alone. An earlier session of 18 scenes had no takeover and gave no data. Only the human-controlled steps are used for training.
**Training:** 50 demonstrations + 20 corrections from scratch, same configuration and number of steps as E01, seeds 0-2.

| Test scenes (200000-200049) | Before | After |
|---|---|---|
| Wider area | 21, 20, 25 of 50 (44%) | 43, 26, 28 of 50 (65%) |
| Taught area | 38, 43, 42 of 50 (82%) | 50, 43, 47 of 50 (93%) |

The programmed controller solves 50/50 in both areas.

**Limits:** large spread after correction (52-86%). Corrections were collected on seed 0's failures, and seed 0 improved most; with three seeds this may be chance. No control with 20 ordinary demonstrations in the wider area, so the gain cannot be attributed to the takeover format rather than to more, wider data. The films show seed 0, the best one.
Reproduce: `train.py --demos 50 --corrections datasets/corrections/lift_spread22.hdf5 --seed S`, `evaluate.py --split test --spread 0.22`, `plot_comparison.py correction`.
