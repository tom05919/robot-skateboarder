"""Body-reference checks only. No scored tricks or trained controller."""
import unittest

import mujoco as mj
import numpy as np

from src.g1 import build
from src.reference import overlap
from src.tre_reference import rear_gap


class TreReferenceTests(unittest.TestCase):
    def test_rear_scoop_before_release(self):
        r = dict(np.load("assets/tre.npz"))
        m = build()
        d = mj.MjData(m)
        root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
        adr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        pop = round(float(r["t_pop"] * r["fps"]))
        frames = np.arange(pop - 5, pop + 1)
        poses, angles, toes = [], [], []
        for i in frames:
            d.qpos[:7] = r["support_pose"][i]
            d.qpos[root:root+3] = r["root_pos"][i]
            d.qpos[root+3:root+7] = r["root_quat"][i]
            d.qpos[adr] = r["joint_pos"][i]
            mj.mj_kinematics(m, d)
            shoe = d.site("g1_right_foot")
            forward = shoe.xmat.reshape(3, 3)[:, 0]
            angles.append(-np.arcsin(forward[2]))
            toe = shoe.xpos + .092 * forward
            toes.append(d.body("board").xmat.reshape(3, 3).T @ (toe - d.qpos[:3]))
            poses.append(d.qpos.copy())

        with np.load("assets/human_tre.npz") as h:
            cj = -np.arcsin(np.interp(r["human_time"][frames], h["time"], h["shoe_dir"][:, 1, 2]))
        np.testing.assert_allclose(angles, cj, atol=np.radians(2))
        self.assertGreater(angles[-1], np.radians(12))
        pitch = list(r["joint_names"]).index("right_ankle_pitch_joint")
        self.assertGreater(np.ptp(r["joint_pos"][frames, pitch]), np.radians(20))
        self.assertGreater(toes[-1][1] - toes[0][1], .03)  # Heelward pull while still loaded.
        self.assertLess(toes[-1][0], -.238)
        self.assertLess(np.abs(rear_gap(m, poses)).max(), .002)

    def test_source(self):
        with np.load("assets/human_tre.npz") as h:
            self.assertTrue(np.all(np.diff(h["time"]) > 0))
            np.testing.assert_allclose(np.linalg.det(h["rot"]), 1, atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(h["shoe_dir"], axis=-1), 1, atol=1e-5)
            self.assertTrue((h["landmarks"][:, 0, 0] > h["landmarks"][:, 1, 0]).all())
            # The nose occludes the front toes around the tail strike.
            self.assertFalse(h["visible"][np.abs(h["picture_time"]).argmin(), 2:4].any())

    def test_motion_and_clearance(self):
        r = dict(np.load("assets/tre.npz"))
        m = build()
        d = mj.MjData(m)
        root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
        joints = m.actuator_trnid[:, 0]
        q = r["joint_pos"]
        lo, hi = m.jnt_range[joints].T
        self.assertTrue(((q >= lo) & (q <= hi)).all())
        self.assertLess(abs(np.diff(q, axis=0)).max() * r["fps"], 20)
        self.assertLess(r["t_front_catch"], r["t_rear_catch"])
        self.assertLessEqual(r["t_rear_catch"], r["t_land"])
        t = np.arange(len(q)) / r["fps"]
        flying = (t > r["t_pop"]) & (t < r["t_land"] - 1e-8)
        np.testing.assert_array_equal(flying, ~r["support_valid"])
        self.assertTrue(np.isnan(r["support_pose"][flying]).all())
        Q = np.tile(m.qpos0, (len(t), 1))
        Q[:, :7] = r["support_pose"]
        Q[flying, :7] = [0, 0, -5, 1, 0, 0, 0]
        Q[:, root:root+3], Q[:, root+3:root+7], Q[:, m.jnt_qposadr[joints]] = r["root_pos"], r["root_quat"], q
        self.assertTrue(np.isfinite(Q).all())
        self.assertLess(overlap(m, Q[~flying]).max(), .004)
        com, gap, hands = [], [], []
        for i, pose in enumerate(Q):
            d.qpos[:] = pose
            mj.mj_forward(m, d)
            for contact in d.contact:
                names = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
                self.assertFalse(all(b.startswith("g1_") for b in names), (i, names))
            com.append(d.subtree_com[m.body("g1_pelvis").id].copy())
            gap.append(d.site("g1_left_foot").xpos[0] - d.site("g1_right_foot").xpos[0])
            hands.append([d.body(f"g1_{s}_wrist_yaw_link").xpos[2] for s in ("left", "right")])
        self.assertGreater(max(gap), .5)
        self.assertTrue((np.ptp(hands, axis=0) > .4).all())
        self.assertLess(abs(np.array(com)[:, 1]).max(), .03)
        self.assertAlmostEqual(2 * np.polyfit(t[flying], np.array(com)[flying, 2], 2)[0], -9.81, delta=1)
