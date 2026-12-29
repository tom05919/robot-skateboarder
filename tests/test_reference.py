import unittest

import mujoco as mj
import numpy as np

from src.g1 import build
from src.reference import overlap


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = dict(np.load("assets/ollie.npz"))
        cls.m = m = build()
        joints = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
        root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
        cls.limits = m.jnt_range[joints].T
        cls.Q = np.tile(m.qpos0, (len(cls.r["root_pos"]), 1))
        cls.Q[:, :3], cls.Q[:, 3:7] = cls.r["board_pos"], cls.r["board_quat"]
        cls.Q[:, root:root + 3], cls.Q[:, root + 3:root + 7] = cls.r["root_pos"], cls.r["root_quat"]
        cls.Q[:, m.jnt_qposadr[joints]] = cls.r["joint_pos"]
        cls.t = np.arange(len(cls.Q)) / 50
        cls.names = [m.actuator(i).name[3:] for i in range(m.nu)]

    def test_names_and_limits(self):
        self.assertEqual(list(self.r["joint_names"]), self.names)
        q = self.r["joint_pos"]
        self.assertTrue(((q >= self.limits[0]) & (q <= self.limits[1])).all())
        self.assertLess(abs(np.diff(q, axis=0)).max() * 50, 20)  # The slowest leg motor tops out at 20 rad/s.

    def test_feet_do_not_cut_the_board(self):
        self.assertLess(overlap(self.m, self.Q).max(), .004)

    def test_feet_stay_on_when_they_should(self):
        d, feet = mj.MjData(self.m), ("g1_left_foot", "g1_right_foot")
        place = np.zeros((len(self.Q), 2, 3))
        for i, q in enumerate(self.Q):
            d.qpos[:] = q
            mj.mj_kinematics(self.m, d)
            for k, name in enumerate(feet):
                place[i, k] = d.xmat[self.m.body("board").id].reshape(3, 3).T @ (d.site(name).xpos - d.body("board").xpos)
        before = self.t < self.r["t_pop"] - .1
        after = self.t > self.r["t_land"] + .05
        for part in (before, after):
            self.assertLess(np.ptp(place[part][:, :, :2], axis=0).max(), .015)  # No sliding while riding.
        self.assertTrue((place[before][:, 1, 0] < -.25).all())  # Back foot on the tail.
        self.assertTrue((place[before][:, 0, 0] > .05).all())   # Front foot behind the front bolts.

    def test_pop_and_flight(self):
        d, ground, tail = mj.MjData(self.m), self.m.geom("ground").id, self.m.geom("tail").id
        pop, land = self.r["t_pop"], self.r["t_land"]
        height = np.zeros(len(self.Q))
        com = np.zeros(len(self.Q))
        for i, q in enumerate(self.Q):
            d.qpos[:] = q
            mj.mj_kinematics(self.m, d)
            mj.mj_comPos(self.m, d)
            height[i] = mj.mj_geomDistance(self.m, d, ground, tail, 1., None)
            com[i] = d.subtree_com[self.m.body("g1_pelvis").id][2]
        self.assertLess(height[abs(self.t - pop) < .025].min(), .003)
        self.assertGreater(height.min(), -.003)
        air = (self.t > pop + .04) & (self.t < land - .04)
        fall = np.gradient(np.gradient(com, .02), .02)[air].mean()
        self.assertAlmostEqual(fall, -9.81, delta=1.5)  # Off the ground, only gravity acts.
        self.assertGreater(self.t[-1] - land, 1.2)       # Long enough to score a ride away.


if __name__ == "__main__":
    unittest.main()
