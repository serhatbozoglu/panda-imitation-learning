"""Phase 0 smoke tests: dependency versions, GPU, MuJoCo physics, robosuite Lift.

All tests are headless (no viewer windows).
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

BALL_XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 1.0">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_mujoco_version_is_supported_by_robosuite() -> None:
    major, minor = (int(x) for x in mujoco.__version__.split(".")[:2])
    assert (major, minor) >= (3, 3) and major < 4, (
        f"MuJoCo {mujoco.__version__} is outside the range validated for robosuite 1.5.1 "
        "(see docs/decisions/DECISION_LOG.md ADR-001)"
    )


def test_mujoco_free_fall() -> None:
    model = mujoco.MjModel.from_xml_string(BALL_XML)
    data = mujoco.MjData(model)
    z0 = float(data.qpos[2])
    for _ in range(100):  # 0.2 s
        mujoco.mj_step(model, data)
    z1 = float(data.qpos[2])
    expected_drop = 0.5 * 9.81 * 0.2**2
    assert z1 < z0
    assert abs((z0 - z1) - expected_drop) < 0.01


@pytest.mark.gpu
def test_cuda_matmul() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    a = torch.randn(1024, 1024, device="cuda")
    c = a @ a
    torch.cuda.synchronize()
    assert torch.isfinite(c).all().item()


def _make_lift():
    import robosuite as suite

    return suite.make(
        "Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        control_freq=20,
        horizon=200,
    )


@pytest.mark.sim
def test_lift_env_runs() -> None:
    env = _make_lift()
    try:
        obs = env.reset()
        for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "cube_pos"):
            assert key in obs, f"missing observation {key}"
        assert obs["robot0_eef_pos"].shape == (3,)
        low, high = env.action_spec
        assert env.action_dim == low.shape[0] == high.shape[0]
        for _ in range(50):
            obs, reward, done, info = env.step(np.zeros(env.action_dim))
        assert np.all(np.isfinite(obs["robot0_eef_pos"]))
    finally:
        env.close()


@pytest.mark.sim
def test_lift_reset_is_deterministic_with_seed() -> None:
    # robosuite 1.5.1 Lift has no `seed` argument; its placement sampler draws
    # from the global NumPy RNG, so we seed that.
    cubes = []
    for _ in range(2):
        env = _make_lift()
        try:
            np.random.seed(123)
            cubes.append(env.reset()["cube_pos"].copy())
        finally:
            env.close()
    np.testing.assert_allclose(cubes[0], cubes[1])
