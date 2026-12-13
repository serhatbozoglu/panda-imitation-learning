# E02 - Human, learned robot and program, Lift

2026-12-13, simulation only. Test scenes 200000-200019, 20 s limit, one human operator with a keyboard, one try per scene.

| Controller | Solved | Median time when solved | Attempts touching the table |
|---|---|---|---|
| Human | 18/20 | 9.6 s | 4/20 |
| Learned, 50 demonstrations (seeds 0/1/2) | 15, 16, 17 of 20 | 8.5 s pooled | 29/60 |
| Programmed | 20/20 | 2.8 s | 0/20 |

**Limits:** 20 scenes and one operator; the human-learned gap is not conclusive. Times are simulated seconds.
Reproduce: `human_trial.py`, `evaluate.py --split test`, `plot_comparison.py mastery`.
