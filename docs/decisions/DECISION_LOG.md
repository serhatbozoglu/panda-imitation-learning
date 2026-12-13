# Decision Log

## ADR-001 — Pin MuJoCo to 3.3.x for robosuite 1.5.1 (2026-12-13)
**Status:** done and verified (mujoco 3.3.7).

**Problem.** `suite.make("Lift", robots="Panda")` failed with `AssertionError` in
`robosuite/utils/binding_utils.py:get_joint_qpos_addr`
(`assert joint_type in (mjJNT_HINGE, mjJNT_SLIDE)`).

**Root cause (measured).** The joint types were correct (3 = HINGE, 2 = SLIDE). `x in (a, b)` evaluates
`a == x`, with the MuJoCo enum on the left and a NumPy `int32` on the right:

| Expression | mujoco 4.1.0 | mujoco 3.3.7 |
|---|---|---|
| `mjJNT_HINGE == np.int32(3)` | False | True |
| `np.int32(3) in (mjJNT_HINGE,)` | False | True |
| `np.int32(3) == mjJNT_HINGE` | True | not measured |

MuJoCo 4.1.0 was installed because robosuite 1.5.1 declares `mujoco>=3.2.3` with no upper bound.
robosuite's own `master` caps it at `<3.10`.

**Decision.** `mujoco>=3.3.0,<3.4`; robosuite stays at 1.5.1, unpatched.
Re-locking also moved mink 1.4.0 -> 1.1.0; the torch entries are unchanged.

## ADR-002 — Dataset format and learning stack (2026-12-13)
robomimic-compatible HDF5 (`data/demo_i/{obs,actions,rewards,dones,states}`, `env_args` attr) plus project metadata (`source`, seed, timestamps, interventions). First policy is an in-house PyTorch BC-MLP (transparent, easy to explain mathematically). LeRobot is not added. Installing robomimic itself is re-evaluated in Phase 6 (dependency risk).

## ADR-004 — Episodes are determined by a seed; the model is fixed (2026-12-13)
robosuite draws from the global NumPy RNG, and its default hard reset also resamples the Lift cube's size, which is not observed. `TaskEnv` builds the model once from `model_seed`, uses `hard_reset=False`, and seeds each reset (restoring the global RNG). Same seed + same actions reproduces states bit for bit (tested). Demo, validation and test episodes use disjoint seed ranges (`seeds.py`).

## ADR-005 — GLFW window instead of a pynput hook (2026-12-13)
Changes the approved plan. pynput listens to keys typed in every application; GLFW (already a MuJoCo dependency) only receives keys for our window, reports key releases and supports gamepads. The same window serves the showcase and, in Phase 2, teleoperation.

## ADR-006 — Demonstration protocol (2026-12-13)
The scene is frozen until the operator's first key, so every episode starts exactly at its seed and replays bit for bit. The operator keeps (Y) or discards (N) each attempt; all attempts go to `<task>.attempts.jsonl`, because discarded ones also cost human time. One file holds one source (human, scripted, correction); mixing is refused. Files store simulator states, so camera images can be rendered later without re-recording.

## ADR-007 — Fixed-length training, final network kept (2026-12-13)
Pipeline check on Lift with **scripted** demonstrations, training seed 0. With 50 demonstrations, choosing the lowest validation MSE (step 2200 of 4000) solved 6/20 validation scenes; a 20000-step run had a higher best validation MSE (0.0097 vs 0.0047) but solved 15/20. That comparison also changed the split (1 instead of 10 held-out episodes). We therefore train 20000 steps and keep the final network; validation loss is reported only.

| Scripted demonstrations | Solved, 50 validation scenes |
|---|---|
| 1 | 0 |
| 5 | 0 |
| 20 | 4 |
| 50 | 46 |

Reproduced from `datasets/scripted/lift.hdf5`. One training seed and not human data: do not publish as E01.

## ADR-008 — Object-relative inputs and action sequences (2026-12-13)
The first method solved no scene after 10 human lessons. Exploratory comparison on the same 10 human Lift demonstrations (8 for training, fixed split), three training seeds x 21 **validation** scenes, 19 variants. Selection of results:

| Inputs | Sequence predicted / executed | Input noise | Steps | Solved |
|---|---|---|---|---|
| absolute | 1 / 1 | 0 | 20000 | 0/63 |
| relative | 1 / 1 | 0.1 | 20000 | 1/63 |
| absolute | 16 / 8 | 0.1 | 20000 | 0/63 |
| relative | 16 / 8 | 0 | 4000 | 5/63 |
| relative | 16 / 8 | 0.1 | 4000 | 19/63 |
| relative | 16 / 16 | 0.1 | 4000 | **35/63** |
| relative | 32 / 16 | 0.1 | 4000 | 30/63 |

Decision: relative inputs, 16/16, noise 0.1 (`configs/train_chunked.yaml`); the first method stays as `configs/train_bc.yaml`. Both ingredients are needed together.

Caution: the winner was picked on these scenes. Re-run through the project code with a different train/held-out split per seed it solved 10, 7 and 2 of 21 (19/63), so 35/63 is optimistic and the variance between runs is large. The test split has not been used yet; keep it for the final curve.
