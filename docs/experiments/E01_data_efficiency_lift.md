# E01 - Data efficiency, Task 01 (Lift), human demonstrations

2026-12-13, simulation only. One operator (the project author), keyboard teleoperation.

**Data:** 54 demonstrations kept, 52 solved, from 57 attempts and 14.7 min of human time. Subsets are the first N solved demonstrations, so they are nested; 20% of each subset is held out (none for N = 1).
**Method:** `configs/train_chunked.yaml` (ADR-008), training seeds 0-2. State-based: the policy receives the exact simulated object pose.
**Evaluation:** test scenes 200000-200049, first use of the test split, the same 50 scenes for every policy, 20 s limit.

| Demonstrations | Solved per training seed (of 50) | Mean |
|---|---|---|
| 1 | 0, 0, 0 | 0% |
| 5 | 13, 11, 21 | 30% |
| 10 | 20, 11, 12 | 29% |
| 20 | 23, 30, 30 | 55% |
| 50 | 38, 43, 42 | 82% |

**Limits:** 5 and 10 demonstrations cannot be told apart. Later demonstrations were recorded by a more practised operator, so quantity and quality are confounded. Three training seeds. The method was chosen using the first 10 demonstrations and validation scenes. The scripted controller solved 50/50 on validation scenes and 50/50 on these test scenes (results/metrics/lift_test_scripted.json). In 73 of 150 episodes the 50-demonstration policies touched the table at least once.

Reproduce: `train.py --demos N --seed S`, `evaluate.py --split test --checkpoint ...`, `plot_learning_curve.py --split test`.
