"""Stairs: the physics, what training knows about them, the target motions, and the scorer."""
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from src.events import score
from src.g1 import build
from src.stairs import LANE, MOST, RISE, RUN, height
from tests.test_ride import fake_ollie, fake_tre

try:
    import torch
except ImportError:
    torch = None
if torch:
    from src.train.body import FRONT, REAR, TAIL, WHEEL, Body
    from src.train.ref import Ref, Refs, stairs
    from src.train.sim import NativeSim, WarpSim
    from src.train.task import CAUSES, ROLL, STEP, Task

FLAT = [Path("runs/m3/ref/cue.npz"), Path("runs/m5/ref/tre_wait.npz")]
CLIPS = [Path(f"runs/m6/ref/{t}_{n}.npz") for t in ("ollie", "tre_flip") for n in range(1, MOST + 1)]


class GeometryTests(unittest.TestCase):
    def test_height_matches_the_boxes(self):
        m = build(stairs=True)
        d, hit = mj.MjData(m), np.zeros(1, np.int32)
        mj.mj_forward(m, d)
        rng = np.random.default_rng(0)
        for _ in range(300):
            n = rng.integers(0, MOST + 1)
            x, y = rng.uniform(-1.5, 1.5), n * LANE + rng.uniform(1.2, 2.5)  # Beside the robot, which stands in the flat lane.
            if min(abs(x - k * RUN) for k in range(MOST)) < 1e-3:
                continue
            down = 5 - mj.mj_ray(m, d, [x, y, 5.], [0, 0, -1.], None, 1, -1, hit)
            self.assertAlmostEqual(down, float(height(np.float64(x), np.float64(y))), places=6)

    def test_the_robot_is_the_same(self):
        a, b = build(), build(stairs=True)
        self.assertEqual((a.nq, a.nv, a.nu), (b.nq, b.nv, b.nu))
        np.testing.assert_array_equal(a.body_mass, b.body_mass)


class ScorerTests(unittest.TestCase):
    def down(self, make=fake_ollie, stairs=2, **changes):
        """The hand-made trick, from a platform. The board is past the last step when it lands."""
        t = make(**changes)
        extra = {"stairs": np.zeros(len(t), bool), "x_m": 2. * (t.time_s - 1.) - .12}
        extra.update({k: changes_(t.time_s, extra[k]) for k, changes_ in getattr(self, "more", {}).items()})
        t.gap_m[t.gap_m > 0] += stairs * RISE
        names = [*t.dtype.names, *extra]
        return np.rec.fromarrays([*(t[k] for k in t.dtype.names), *extra.values()], names=names)

    def test_accepts_clean_tricks_down_stairs(self):
        for n in range(1, MOST + 1):
            self.assertEqual(score(self.down(stairs=n), stairs=n), "ollie")
            self.assertEqual(score(self.down(fake_tre, stairs=n), "tre flip", stairs=n), "tre flip")

    def test_rolling_off_is_not_a_pop(self):
        self.assertEqual(score(self.down(gap_m=lambda t, v: v * .2), stairs=2), "weak pop")

    def test_touching_a_step_fails(self):
        self.more = {"stairs": lambda t, v: v | (t > 1.34) & (t < 1.36)}
        self.assertEqual(score(self.down(), stairs=2), "hit the stairs")

    def test_popping_after_the_edge_fails(self):
        self.more = {"x_m": lambda t, v: v + .25}  # The nose is over the drop, but the rear wheels are still on the platform.
        self.assertEqual(score(self.down(), stairs=2), "ollie")
        self.more = {"x_m": lambda t, v: v + .34}
        self.assertEqual(score(self.down(), stairs=2), "popped after the edge")


@unittest.skipUnless(torch, "Training needs torch")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = Body(stairs=True)

    def state(self, x, n, lift=0., pitch=0.):
        q = self.body.start.copy()
        q[[self.body.bq, self.body.rq]] += x
        q[[self.body.bq + 1, self.body.rq + 1]] += n * LANE
        q[[self.body.bq + 2, self.body.rq + 2]] += float(height(np.float64(x), np.float64(n * LANE))) + lift
        mj.mju_axisAngle2Quat(q[self.body.bq + 3:self.body.bq + 7], np.array([0, 1., 0]), pitch)
        return q

    def test_heights_above_the_steps(self):
        """What the learned dynamics are told about clearance must agree with MuJoCo's own distances, except beside a step's face."""
        m, d = self.body.m, mj.MjData(self.body.m)
        steps = [g for g in range(m.ngeom) if m.geom(g).name.startswith("stair") or m.geom(g).name == "ground"]
        for x, n, lift, pitch in ((-2., 0, .1, 0.), (-2., 3, .1, 0.), (-2., 2, .1, -.4), (3., 3, .2, .3), (3., 1, .05, 0.)):
            d.qpos[:] = self.state(x, n, lift, pitch)
            mj.mj_kinematics(m, d)
            s = self.body.read(torch.tensor(d.qpos, dtype=torch.float32)[None], torch.zeros(1, m.nv))
            got = self.body.heights(s, True)[0]
            for i, name in enumerate(("tail", "nose")):
                near = steps if x < 0 else [m.geom("ground").id]  # MuJoCo can return 0 for a mesh and a box that are far apart.
                want = min(mj.mj_geomDistance(m, d, g, m.geom(name).id, 9., None) for g in near)
                self.assertAlmostEqual(float(got[i]), want, delta=1e-3)

    def test_warp_matches_native_on_a_platform_and_off_its_edge(self):
        states = [self.state(-2., 2), self.state(-2., 3, .08), self.state(-.15, 1, .03)]
        q = torch.tensor(np.stack(states), dtype=torch.float32)
        v = torch.zeros(3, self.body.m.nv)
        v[:, [self.body.bv, self.body.rv]], v[:, self.body.wheel_v] = 1.5, 1.5 / float(self.body.wheel_r)
        sims, still = (WarpSim(self.body, 3), NativeSim(self.body, 3)), (self.body.q0 + self.body.load).expand(3, 29)
        seen = torch.zeros(3, 7, dtype=torch.bool)
        for s in sims:
            s.write(torch.ones(3, dtype=torch.bool), q, v)
        for _ in range(8):
            for s in sims:
                s.step(still, still)
            a, b = (self.body.read(s.qpos, s.qvel) for s in sims)
            torch.testing.assert_close(a.bp, b.bp, atol=3e-3, rtol=0)
            torch.testing.assert_close(a.q, b.q, atol=8e-3, rtol=0)
            seen |= sims[1].flags
        self.assertTrue(seen[:, [FRONT, REAR, WHEEL]].all())
        self.assertFalse(sims[0].overflow.any())

    @unittest.skipUnless(all(p.exists() for p in FLAT + CLIPS), "Write them with src.stair_clips")
    def test_target_motions(self):
        self.assertTrue(stairs([str(p) for p in FLAT + CLIPS]))
        self.assertFalse(stairs(",".join(map(str, FLAT))))
        flat = [Ref(str(p), self.body, world=True) for p in FLAT]
        for i, path in enumerate(CLIPS):
            r, n, base = Ref(str(path), self.body, world=True), i % 3 + 1, flat[i // 3]
            with self.subTest(clip=path.name):
                t, f = Task(self.body, r), torch.arange(r.T)
                self.assertEqual((r.stairs, r.trick), (n, base.trick))
                pay = t.reward(r.S, r.on, f, r.act[(f - 1).clamp(min=0)], r.act[(f - 2).clamp(min=0)]) / STEP
                rolling = ~t.landed | (r.S.bv[:, 0] > ROLL)
                self.assertGreater(pay[rolling].min(), .75)
                self.assertFalse(t.over(r.S, r.on, f).any())
                gap = self.body.heights(r.S, True).amin(-1)
                self.assertGreater(gap[r.pop + 2:r.land - 1].min(), .02)  # Clear of every step on the way down.
                self.assertLess(gap[:r.pop - 12].abs().max(), .006)       # And rolling on the platform before that.
                self.assertLess(gap[r.land + 3:].abs().max(), .006)
                self.assertGreater(r.S.bp[r.land, 0] - .4, (n - 1) * RUN)  # The tail lands past the last step.
                fall = slice(r.catch, r.land)  # No foot has to press on a falling board, but both must be on it again once it lands.
                self.assertFalse(r.on_lo[fall][:, [FRONT, REAR]].any())
                self.assertTrue(r.on_hi[r.land - 2:r.land][:, [FRONT, REAR]].all() and r.on_lo[r.land + 2:][:, [FRONT, REAR]].all())
                apart = (r.S.p[:, 2] - r.S.bp[:, 2])[fall]
                self.assertLess(float(apart.max()), .70)  # Bent legs at touchdown.
                before = (r.act[(f - 1).clamp(min=0)], r.act[(f - 2).clamp(min=0)])
                kick = lambda s: t.reward(s, r.on, f, *before, parts=True)[2]["kick"]
                self.assertEqual(float(kick(r.S).max()), 0)  # The plan never kicks its board away, and doing so costs, but only in the air.
                stomp = kick(r.S._replace(bv=r.S.bv - torch.tensor([0, 0, 2.5])))
                self.assertGreater(float(stomp[r.catch + 2:r.land - 1].min()), 2.)
                self.assertEqual(float(stomp[:r.catch].max() + stomp[r.land:].max()), 0)
                # Well before the pop, the policy is told exactly what it is told on flat ground.
                a, b = r.pop - 40, base.pop - 40
                torch.testing.assert_close(r.goal[a], base.goal[b], atol=2e-2, rtol=0)

    @unittest.skipUnless(all(p.exists() for p in CLIPS), "Write them with src.stair_clips")
    def test_touching_a_step_ends_the_attempt(self):
        hit = CAUSES.index("hit_step")
        for path in CLIPS:
            r = Ref(str(path), self.body, world=True)
            task, f = Task(self.body, r), torch.arange(r.T)
            with self.subTest(r.name):
                self.assertLess(float(task.lost(r.S, r.on, f)[:, hit].max()), -1)  # Never by the target itself, not even while rolling up.
                f = r.land - 4  # Falling past the last step, but 40 cm short of where it should be.
                s = r.S.map(lambda x: x[f][None])
                edge = (r.stairs - 1) * RUN
                short = s._replace(bp=torch.tensor([[edge + .1, float(s.bp[0, 1]), RISE + .056]]), bR=torch.eye(3)[None])
                self.assertGreater(float(task.lost(short, r.on[f][None], torch.tensor([f]))[0, hit]), 0)
                clear = short._replace(bp=short.bp + torch.tensor([.4, 0, 0]))  # Tail past the edge.
                self.assertLess(float(task.lost(clear, r.on[f][None], torch.tensor([f]))[0, hit]), -1)

    @unittest.skipUnless(all(p.exists() for p in CLIPS), "Write them with src.stair_clips")
    def test_a_little_early_is_not_lost_but_rolling_off_is(self):
        clips = [Ref(str(p), self.body, world=True) for p in CLIPS]
        for r, task in [(r, Task(self.body, r)) for r in clips]:
            with self.subTest(r.name):
                falling = range(int(r.S.bp[:, 2].argmax()) + 2, r.land - 2)
                at = lambda f: r.S.map(lambda x: x[f][None])
                for f in falling:
                    for off in (-2, 2):
                        g = f + off
                        margins = task.lost(at(g), r.on[g][None], torch.tensor([f]))[0]
                        self.assertLess(float(margins[[0, 4, 5]].max()), 0, (f, off, margins))
                top = int(r.S.bp[:, 2].argmax())  # Without a pop the board is still at platform height here.
                s = at(top)
                s = s._replace(bp=s.bp * torch.tensor([1., 1, 0]) + torch.tensor([0, 0, float(r.S.bp[0, 2])]))
                self.assertGreater(float(task.lost(s, r.on[0][None], torch.tensor([top])).max()), 0)

    def test_cue_comes_at_the_right_moment(self):
        """However fast it rolls in, a start is placed so that the pop happens near the same spot."""
        r = Ref(str(CLIPS[2]), self.body, world=True)
        def pop(scale, seed=0):
            q, v, change = r.start(0, np.random.default_rng(seed), scale)
            return q[self.body.bq] - change["stance_x"] + v[self.body.bv] * r.pop / 50
        for seed in range(20):
            self.assertAlmostEqual(pop(1., seed), pop(0.), delta=.061)


if __name__ == "__main__":
    unittest.main()
