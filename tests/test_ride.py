import unittest

import numpy as np

from src.events import debounce, events, score
from src.ride import HZ, START, Rider, stood, trial


def fake_ollie(**changes):
    """A hand-made recording of a clean ollie. Tests the judge only. No simulated ollie exists yet."""
    t = np.arange(5 * HZ) / HZ
    up, down = 1.0, 1.35
    air = (t >= up) & (t < down)
    trace = {
        "time_s": t, "front_foot": ~((t > .95) & (t < 1.25)), "rear_foot": ~((t > 1.0) & (t < 1.25)),
        "foot_ground": np.zeros(t.size, bool), "body_ground": np.zeros(t.size, bool),
        "tail_ground": (t > .97) & (t < up), "wheels": ~air, "deck_ground": np.zeros(t.size, bool),
        "gap_m": np.where(air, .15 * np.sin(np.pi * (t - up) / (down - up)), 0), "spin_rad": np.zeros(t.size),
        "flip_rad": np.zeros(t.size), "yaw_rad": np.zeros(t.size), "pelvis_z_m": np.full(t.size, .85), "upright": np.ones(t.size),
        "vx_m_s": np.ones(t.size), "body_deck": np.zeros(t.size, bool),
    }
    trace.update({k: f(t, trace[k]) for k, f in changes.items()})
    return np.rec.fromarrays(list(trace.values()), names=list(trace))


def fake_tre(spin=-360, flip=-360, **changes):
    """The same recording with the board turning from the scoop at .92 s until the catch. Heading wraps, as measured."""
    part = lambda t: np.clip((t - .92) / .36, 0, 1)
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    return fake_ollie(yaw_rad=lambda t, v: wrap(np.radians(spin) * part(t)), flip_rad=lambda t, v: np.radians(flip) * part(t), **changes)


class RiderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rider = Rider()
        cls.stand = trial(cls.rider, cls.rider.steady(), 0, 3)
        cls.roll = trial(cls.rider, cls.rider.steady(.5), .5, 3)

    def test_model(self):
        m = self.rider.model
        self.assertEqual(m.nu, 29)
        self.assertEqual(m.neq, 0)  # No welds or other hidden links between rider and board.
        self.assertAlmostEqual(m.body_subtreemass[self.rider.pelvis], 33.34, delta=.05)
        self.assertGreater(m.body("g1_left_ankle_roll_link").id, 0)

    def test_saved_start_matches(self):
        saved = np.load(START)
        np.testing.assert_allclose(saved["qpos"], self.rider.qpos, atol=1e-6)
        np.testing.assert_allclose(saved["target"], self.rider.target, atol=1e-6)

    def test_clean_start(self):
        for t in (self.stand, self.roll):
            self.assertTrue(t.front_foot[:HZ // 10].all() and t.rear_foot[:HZ // 10].all())
            self.assertLess(t.penetration_m.max(), .001)
            self.assertEqual(t.gap_m.max(), 0)  # The start never launches the board.
        limits = self.rider.model.actuator_ctrlrange.T
        self.assertTrue(((self.rider.target > limits[0]) & (self.rider.target < limits[1])).all())
        self.assertGreater(self.stand.front_x_m[0], 0)  # Regular stance, left foot toward the nose.

    def test_stand_and_roll(self):
        for t, speed in ((self.stand, 0), (self.roll, .5)):
            self.assertTrue(stood(t))
            self.assertLess(t.torque_share.max(), .5)
            self.assertLess(np.ptp(t.front_x_m) + np.ptp(t.rear_x_m), .01)
            self.assertAlmostEqual(t.vx_m_s[-1], speed, delta=.02)

    def test_reset_repeats(self):
        again = trial(self.rider, self.rider.steady(.5), .5, 1)
        np.testing.assert_array_equal(again, self.roll[:HZ])

    def test_feedback_is_what_balances(self):
        self.assertFalse(stood(trial(self.rider, self.rider.frozen(), 0, 5)))

    def test_shove(self):
        for toes in (-40, 40):
            t = trial(self.rider, self.rider.steady(1.), 1., 3, push=(.5, .1, np.array([0, toes, 0])))
            self.assertTrue(stood(t))

    def test_jump_without_board_is_not_a_trick(self):
        t = trial(self.rider, self.rider.jump(), 0, 2)
        self.assertGreater((~t.front_foot & ~t.rear_foot).sum() / HZ, .03)
        self.assertEqual(score(t), "board never left the ground")
        names = [name for _, name in events(t)]
        for name in ("setup", "crouch", "front foot off", "rear foot off", "front foot catch"):
            self.assertIn(name, names)


class JudgeTests(unittest.TestCase):
    def test_debounce(self):
        t = np.arange(0, .1, .001)
        flag = (t > .02) & (t < .06)
        flag[40:43] = False  # A 3 ms chatter gap closes. A lone 2 ms blip goes.
        flag[80:82] = True
        out = debounce(flag, t, blip=.005)
        self.assertTrue(out[25:55].all())
        self.assertFalse(out[75:].any())

    def test_accepts_a_clean_ollie(self):
        t = fake_ollie()
        self.assertEqual(score(t), "ollie")
        order = [name for _, name in events(t) if name in ("setup", "tail strike", "flight", "touchdown")]
        self.assertEqual(order, ["setup", "tail strike", "flight", "touchdown"])

    def test_rejects_near_misses(self):
        late = lambda t, v: v | (t > 1.8)
        for reason, changes in {
            "no tail strike before takeoff": {"tail_ground": lambda t, v: v & False},
            "weak pop": {"gap_m": lambda t, v: v * .1},
            "wrong rotation": {"spin_rad": lambda t, v: np.pi * np.clip((t - 1) / .35, 0, 1)},
            "missed catch": {"front_foot": lambda t, v: v & (t < .95)},
            "rider left the board": {"foot_ground": lambda t, v: v | (t > 1.2)},
            "did not ride away": {"body_ground": late},
            "stopped rolling": {"vx_m_s": lambda t, v: np.where(t > 1.5, 0, v)},
            "held the board": {"body_deck": lambda t, v: v | (t > 1.6) & (t < 2)},
        }.items():
            with self.subTest(reason=reason):
                self.assertEqual(score(fake_ollie(**changes)), reason)

    def test_short_lapses_after_landing_are_forgiven(self):
        """Touchdown is at 1.35 s and the feet are first checked at 1.45 s. No single instant may decide an attempt."""
        during = lambda a, b, value: lambda t, v: np.where((t > a) & (t < b), value, v)
        for name, column, value in (("foot", "front_foot", False), ("other foot", "rear_foot", False), ("wheels", "wheels", False), ("speed", "vx_m_s", -1.)):
            for start in (1.44, 1.6, 3.):
                with self.subTest(name=name, start=start):
                    self.assertEqual(score(fake_ollie(**{column: during(start, start + .03, value)})), "ollie")
                    self.assertNotEqual(score(fake_ollie(**{column: during(start, start + .08, value)})), "ollie")

    def test_must_stay_in_control_after_landing(self):
        for name, changes in {"falls 2 s later": {"body_ground": lambda t, v: v | (t > 3.35)}, "foot down 2 s later": {"foot_ground": lambda t, v: v | (t > 3.35)},
                              "steps off 2 s later": {"rear_foot": lambda t, v: v & (t < 3.35)}, "tips over": {"upright": lambda t, v: np.where(t > 3, .6, v)}}.items():
            with self.subTest(name=name):
                self.assertEqual(score(fake_ollie(**changes)), "did not ride away")
        self.assertEqual(score(fake_ollie()[:3 * HZ]), "recording too short")

    def test_flip_is_not_an_ollie(self):
        t = fake_ollie(flip_rad=lambda t, v: 2 * np.pi * np.clip((t - 1) / .35, 0, 1))
        self.assertEqual(score(t), "wrong rotation")

    def test_accepts_a_clean_tre_flip(self):
        self.assertEqual(score(fake_tre(), "tre flip"), "tre flip")
        self.assertEqual(score(fake_tre(-335, -385), "tre flip"), "tre flip")  # Landed a little crooked.
        self.assertEqual(score(fake_tre()), "wrong rotation")  # And it is not an ollie.

    def test_rejects_tre_flip_shortcuts(self):
        for name, turns in {"ollie": (0, 0), "360 shove-it": (-360, 0), "kickflip": (0, -360), "varial flip": (-180, -360),
                            "wrong way round": (360, -360), "heelflip": (-360, 360), "two flips": (-360, -720), "half done": (-250, -250)}.items():
            with self.subTest(name=name):
                self.assertEqual(score(fake_tre(*turns), "tre flip"), "wrong rotation")
        held = {"rear_foot": lambda t, v: v | True}
        self.assertEqual(score(fake_tre(**held), "tre flip"), "board never left the feet")
        self.assertEqual(score(fake_tre(front_foot=lambda t, v: v & (t < .95)), "tre flip"), "missed catch")
        self.assertEqual(score(fake_tre(body_ground=lambda t, v: v | (t > 1.8)), "tre flip"), "did not ride away")


if __name__ == "__main__":
    unittest.main()
