from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from .evaluate import Simulation


class ControllerTests(unittest.TestCase):
    def test_no_board_observation(self):
        sim, other = Simulation(), Simulation()
        m = sim.model
        real, changed = mj.MjData(m), mj.MjData(m)
        sim.start(real)
        other.start(changed)
        rng = np.random.default_rng(694)
        for _ in range(155):
            changed.time = real.time
            changed.qpos[:] = real.qpos
            changed.qvel[:] = real.qvel
            # Randomize board, wheels, trucks and the robot's absolute position and linear speed.
            changed.qpos[:sim.robot_q+3] = rng.normal(size=sim.robot_q+3)
            changed.qvel[:sim.robot_v+3] = rng.normal(size=sim.robot_v+3)
            real.ctrl[:] = sim.act(real)
            np.testing.assert_array_equal(real.ctrl, other.act(changed))
            mj.mj_step(m, real, nstep=32)

    def test_only_robot_is_actuated(self):
        sim = Simulation()
        m = sim.model
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.nu, 29)
        self.assertTrue(m.actuator_forcelimited.all())
        roots = m.body_rootid[m.jnt_bodyid[m.actuator_trnid[:, 0]]]
        self.assertEqual(set(roots), {sim.pelvis})

    def test_default_ollie(self):
        result, fell, gap, duration, _ = Simulation().run()
        self.assertEqual(result, "ollie")
        self.assertFalse(fell)
        self.assertGreater(gap, .10)
        self.assertGreater(duration, .15)

    def test_single_file_ollie(self):
        from . import tiny
        self.assertLess(Path(tiny.__file__).stat().st_size, 1000)
        sim = Simulation(tiny=True)
        self.assertIs(sim.policy, tiny.ollie)
        result, fell, gap, duration, _ = sim.run()
        self.assertEqual(result, "ollie")
        self.assertFalse(fell)
        self.assertGreater(gap, .10)
        self.assertGreater(duration, .15)
