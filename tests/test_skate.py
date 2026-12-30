import os
import unittest

import mujoco as mj
import numpy as np

from src.skate import POLICY, Skater, one

FOUND = os.path.exists(POLICY)


@unittest.skipUnless(FOUND, "no trained policy in runs/m4")
class SkateTests(unittest.TestCase):
    def test_policy_cannot_see_the_board(self):
        """Change everything about the board and its wheels. The motor targets must not move at all."""
        s = Skater()
        m, d, rng = s.model, mj.MjData(s.model), np.random.default_rng(0)
        s.start(d)
        d.qpos[s.qadr] += rng.uniform(-.1, .1, m.nu)
        d.qvel[s.vadr] = rng.normal(size=m.nu)
        plain = s(d).copy()
        board = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == s.board]
        for j in board:
            width, speeds = (7, 6) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE else (1, 1)
            d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + width] += rng.normal(size=width)
            d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + speeds] += rng.normal(size=speeds)
        d.qpos[s.robot_q:s.robot_q + 3] += 5  # Nor where the robot is.
        s.reset()
        np.testing.assert_array_equal(s(d), plain)

    def test_nothing_but_contact_moves_the_board(self):
        m = Skater().model
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.nu, 29)
        moved = {m.body_rootid[m.jnt_bodyid[m.actuator(i).trnid[0]]] for i in range(m.nu)}
        self.assertNotIn(m.body("board").id, moved)

    def test_each_trick_uses_its_own_instructions(self):
        s = Skater()
        for trick in s.tricks:
            s.choose(trick)
            s.reset(start=0)
            self.assertEqual(len(s.z["goal"]), len(s.z["act"]))
            self.assertLess(s.z["wait"], s.z["pop"])
        with self.assertRaises(ValueError):
            s.choose("kickflip")

    def test_waits_then_ollies(self):
        results = [one((POLICY, i, False)) for i in range(3)]
        self.assertGreaterEqual(sum(r[0] == "ollie" for r in results), 2)


if __name__ == "__main__":
    unittest.main()
