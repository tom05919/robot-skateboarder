import unittest

import mujoco as mj
import numpy as np

from src.board import CASES, RATES, WHEELS, setup, simulate


def pop_events(trace):
    """First probe hit, front release, tail strike, apex, front touchdown."""
    front = trace.front_left + trace.front_right
    probe = np.flatnonzero(trace.probe_tail)[0]
    strike = np.flatnonzero(trace.tail_ground)[0]
    return trace.time_s[[
        probe,
        probe + np.flatnonzero(front[probe:] == 0)[0],
        strike,
        trace.nose_z_m.argmax(),
        strike + np.flatnonzero(front[strike:] == 2)[0],
    ]]


class BoardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = {(case, hz): simulate(case, hz) for case in CASES for hz in RATES}

    def test_free_board(self):
        model, _ = setup("rest", RATES[0])
        self.assertAlmostEqual(model.body("board").subtreemass[0], 1.694)
        self.assertEqual(model.nv, 6 + 2 + len(WHEELS))
        self.assertEqual(model.nu, 0)

    def test_mini_dimensions(self):
        m, d = setup("rest", RATES[0])
        mj.mj_forward(m, d)
        mesh = m.mesh("grip")
        start = mesh.vertadr[0]
        vertices = m.mesh_vert[start:start + mesh.vertnum[0]]
        world = vertices @ d.geom("grip_surface").xmat.reshape(3, 3).T
        np.testing.assert_allclose(np.ptp(world, axis=0)[:2], np.array([29, 7.25]) * .0254, atol=1e-6)
        self.assertAlmostEqual(2 * m.geom("front_axle").size[1], 6.9 * .0254)
        self.assertAlmostEqual(2 * m.geom("front_hanger").size[1], .109)
        front, rear = d.geom("front_axle").xpos, d.geom("rear_axle").xpos
        self.assertAlmostEqual(d.geom("middle").xpos[2] - m.geom("middle").size[2] - front[2], .055)
        self.assertAlmostEqual(front[0] - rear[0], .39751)
        for wheel in WHEELS:
            self.assertAlmostEqual(m.geom(wheel).size[0], .025)
            self.assertAlmostEqual(2 * m.geom(wheel).size[1], .0145)
            self.assertAlmostEqual(2 * m.geom(wheel + "_shoulder").size[1], .030)

    def test_stable_integration(self):
        for (case, hz), t in self.traces.items():
            with self.subTest(case=case, hz=hz):
                np.testing.assert_allclose(t.time_s, np.arange(hz) / hz, atol=1e-12)
                self.assertLess(t.penetration_m.max(), 0.004)
                if not t.load_n.any():  # Only the lean fixture does external work.
                    self.assertLessEqual(t.energy_j.max(), t.energy_j[0] + 1e-4)
                for wheel in WHEELS:
                    self.assertTrue(t[wheel][-hz // 5:].all(), wheel)

    def test_rest_and_drop(self):
        for hz in RATES:
            rest, drop = self.traces["rest", hz], self.traces["drop", hz]
            self.assertAlmostEqual(drop.clearance_m[0], 0.05)
            self.assertLess(abs(rest.clearance_m).max(), 0.0002)
            self.assertLess(abs(drop.clearance_m[-hz // 2:]).max(), 0.0002)
            for t in (rest, drop):
                self.assertLess(np.hypot(t.x_m, t.y_m).max(), 1e-5)

    def test_straight_roll(self):
        for hz in RATES:
            t = self.traces["roll", hz]
            self.assertLessEqual(t.vx_m_s.max(), 1.5 + 1e-6)
            self.assertGreater(t.x_m[-1], 1.45)
            self.assertLess(abs(t.y_m).max(), 0.001)
            self.assertLess(t.wheel_slip_m_s.max(), 0.005)
            for wheel in WHEELS:
                # At reset the wheel is tangent to the plane to floating-point precision.
                self.assertTrue(t[wheel][1:].all())

    def test_nose_lift_alone_is_not_a_strike(self):
        for hz in RATES:
            weak = self.traces["weak", hz]
            self.assertTrue(weak.probe_tail.any())
            self.assertGreater(weak.nose_z_m.max() - weak.nose_z_m[0], 0.20)
            self.assertFalse(weak.tail_ground.any())

    def test_tail_strike_and_timestep_sensitivity(self):
        for case in ("pop", "pop_left", "pop_right"):
            coarse, fine = (self.traces[case, hz] for hz in RATES)
            for t in (coarse, fine):
                self.assertTrue(t.probe_tail.any() and t.tail_ground.any())
                self.assertTrue((np.diff(pop_events(t)) > 0).all())
                self.assertGreater(t.nose_z_m.max() - t.nose_z_m[0], 0.20)
                self.assertLess(t.clearance_m.max(), 0.01 if case == "pop" else 0.02)
            # The tail closes on the ground slowly, so its touch time keeps drifting as the step shrinks.
            # Allow half a 20 ms control tick for that, and for the return after multiple bounces.
            coarse_times, fine_times = pop_events(coarse), pop_events(fine)
            self.assertTrue((abs(coarse_times - fine_times) <= [.005, .005, .010, .010, .010]).all())
            # Off-center nose height also creeps up by about 6 mm each time the step halves.
            self.assertAlmostEqual(coarse.nose_z_m.max(), fine.nose_z_m.max(), delta=0.010)
            self.assertAlmostEqual(coarse.pitch_rad.max(), fine.pitch_rad.max(), delta=np.deg2rad(1))
            self.assertAlmostEqual(coarse.yaw_rad[-1], fine.yaw_rad[-1], delta=np.deg2rad(2))

    def test_lean_steers_and_recenters(self):
        for hz in RATES:
            for case, sign in (("lean_left", 1), ("lean_right", -1)):
                t = self.traces[case, hz]
                held = t[hz // 3:hz // 2]
                for wheel in WHEELS:
                    self.assertTrue(held[wheel].all())
                # HUSKY, Eq. 30. The pivot rises 28 mm over a 39 mm run.
                predicted = np.arctan(-(28 / 39) * np.sin(held.roll_rad))
                self.assertGreater(sign * predicted.mean(), np.deg2rad(2))
                np.testing.assert_allclose(held.front_steer_rad, predicted, atol=np.deg2rad(.1))
                np.testing.assert_allclose(held.rear_steer_rad, -predicted, atol=np.deg2rad(.1))
                self.assertGreater(sign * t.y_m[-1], 0.1)
                for angle in (t.front_pivot_rad, t.rear_pivot_rad, t.roll_rad):
                    self.assertLess(abs(angle[-hz // 5:]).max(), np.deg2rad(.1))

    def test_stiffness_comparison(self):
        hz = RATES[0]
        sprung = self.traces["lean_left", hz]
        loose = simulate("lean_left", hz, "loose")
        locked = simulate("lean_left", hz, "locked")
        self.assertLess(locked.y_m[-1], .001)
        self.assertLess(locked.y_m[-1], sprung.y_m[-1])
        self.assertLess(sprung.y_m[-1], loose.y_m[-1])

    def test_regular_stance_signs(self):
        for hz in RATES:
            left, right = self.traces["pop_left", hz], self.traces["pop_right", hz]
            # Regular kickflip starts heel rail (+Y) down. Backside turns nose toward -Y.
            self.assertLess(left.roll_rad[left.probe_tail == 1].min(), -0.001)
            self.assertGreater(right.roll_rad[right.probe_tail == 1].max(), 0.001)
            self.assertLess(right.yaw_rad[-1], -0.005)
            self.assertGreater(left.yaw_rad[-1], 0.005)
            self.assertLess(abs(self.traces["pop", hz].yaw_rad).max(), np.deg2rad(0.01))

    def test_repeatable_strike(self):
        for hz in RATES:
            np.testing.assert_array_equal(self.traces["pop", hz], simulate("pop", hz))


if __name__ == "__main__":
    unittest.main()
