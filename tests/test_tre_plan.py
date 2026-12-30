"""The motion that training copies for the tre flip. It checks poses only. No policy is involved."""
import unittest

import mujoco as mj
import numpy as np

from src.ride import START
from src.tre_plan import FLAT, FPS, PLAN, reference


class TrePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.g1 import build
        cls.r = reference(np.load(PLAN), .6, 1.2)
        cls.m = build()
        cls.flat = round(float(cls.r["t_land"]) * FPS) + FLAT
        d, m, rows = mj.MjData(cls.m), cls.m, []
        board, pelvis = m.body("board").id, m.body("g1_pelvis").id
        for q in cls.r["qpos"][cls.flat:]:
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            R = d.xmat[board].reshape(3, 3)
            feet = [(d.site(f).xpos - d.xpos[board]) @ R for f in ("g1_left_foot", "g1_right_foot")]
            rows.append((np.array(feet), (d.subtree_com[pelvis] - d.xpos[board]) @ R, d.xmat[pelvis].reshape(3, 3)[2, 2]))
        cls.feet, cls.com, cls.upright = (np.array(x) for x in zip(*rows))

    def test_feet_stay_where_they_landed(self):
        self.assertLess(np.ptp(self.feet[..., :2], axis=0).max(), .01)
        self.assertLess(np.abs(self.feet[..., 2] - .01).max(), .003)

    def test_ends_in_the_riding_stance(self):
        calm = np.load(START)["qpos"]
        self.assertGreater(self.upright[FPS:].min(), .999)
        self.assertLess(np.abs(self.com[FPS:, 1]).max(), .01)  # Balanced over the middle of the deck.
        upper = self.m.jnt_qposadr[self.m.actuator_trnid[12:, 0]]
        np.testing.assert_allclose(self.r["qpos"][-1, upper], calm[upper], atol=1e-6)
        speed = np.linalg.norm(np.diff(self.r["board_pos"][-20:, :2], axis=0), axis=1) * FPS
        self.assertTrue(((speed > .8) & (speed < 1.2)).all())  # And it still rolls.

    def test_no_jumps(self):
        step = lambda x: np.abs(np.diff(x, axis=0)).max()
        self.assertLess(step(self.r["joint_pos"][self.flat:]), np.radians(10))
        self.assertLess(step(self.r["root_pos"][self.flat:]), .04)
        lead = self.r["target"][:-1] - self.r["joint_pos"][1:]  # How far the motor commands run ahead of the pose.
        before = step(lead[self.flat - 6:self.flat])
        self.assertLess(step(lead[self.flat - 1:self.flat + 40]), max(before, .2))


if __name__ == "__main__":
    unittest.main()
