# Sources (verified 2026-12-13)

| Topic | Source | What we used |
|---|---|---|
| robosuite 1.5.1 deps | https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.5.1/setup.py | `mujoco>=3.2.3`, no upper bound |
| robosuite master deps | https://raw.githubusercontent.com/ARISE-Initiative/robosuite/master/setup.py | v1.5.2, `mujoco>=3.3.0,<3.10` |
| robosuite releases | https://pypi.org/pypi/robosuite/json | 1.5.1 = 2025-02-08, 1.5.2 = 2025-12-24 |
| MuJoCo 4.0/4.1 changelog | `.venv/.../mujoco/doc/changelog.rst` (bundled) | 4.0.0 = 2026-11-06, package split, breaking changes |
| robosuite docs | https://robosuite.ai/docs/installation.html | no explicit MuJoCo version stated |

To read later (not yet used): MuJoCo docs https://mujoco.readthedocs.io/, robomimic https://robomimic.github.io/, LeRobot https://github.com/huggingface/lerobot, ACT https://arxiv.org/abs/2304.13705, Diffusion Policy https://diffusion-policy.cs.columbia.edu/, DAgger https://arxiv.org/abs/1011.0686, Modern Robotics https://modernrobotics.northwestern.edu/.
