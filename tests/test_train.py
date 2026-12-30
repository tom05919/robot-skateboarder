import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

try:
    import torch
except ImportError:
    torch = None  # Only the training environment has it.
else:
    from src.ride import HZ, SUBSTEPS, trial
    from src.train.__main__ import arguments, train
    from src.train.body import FLAGS, FOOT_GROUND, FRONT, REAR, TAIL, TRACKED, WHEEL, Body, State, flat, unflat
    from src.train.check import run as check
    from src.train.env import Env
    from src.train.evaluate import Controller, Start, attempt
    from src.train.nets import World
    from src.train.ref import Ref, Refs
    from src.train.rot import exp, log, mat_quat, mm, quat_mat
    from src.train.sim import NativeSim, WarpSim, sample_variants, scenes
    from src.train.standin import make
    from src.train.task import OBS, ROLL, STEP, Task
    from src.train.wm import WorldTrainer

REAL = Path("runs/m3/ref/ollie.npz")
TRE = Path("runs/m5/ref/tre_stand.npz")  # The motion that training copies. Written by src.tre_plan in the scoring version of MuJoCo.
SMALL = ["--native", "--num-envs", "8", "--pi-hidden", "32,32", "--wm-hidden", "64,64", "--wm-batch", "32", "--pi-batch", "16", "--warmup", "20",
         "--wm-first", "1", "--no-compile", "--rollout", "8", "--log-every", "2"]


@unittest.skipUnless(torch, "Training needs torch")
class TrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.body, cls.clip = Body(), make()
        cls.ref = Ref(cls.clip, cls.body)
        cls.task = Task(cls.body, cls.ref)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        np.savez(cls.dir / "ref.npz", **cls.clip)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def scrambled(self):
        """A random but valid full state, with everything moving."""
        m, rng = self.body.m, np.random.default_rng(1)
        d = mj.MjData(m)
        d.qpos[:] = self.body.start
        d.qpos[self.body.qadr] += rng.uniform(-.4, .4, 29)
        for a in (self.body.rq, self.body.bq):
            q = rng.normal(size=4) * .3 + [1, 0, 0, 0]
            d.qpos[a:a + 3] += rng.uniform(-.2, .4, 3)
            d.qpos[a + 3:a + 7] = q / np.linalg.norm(q)
        d.qvel[:] = rng.normal(size=m.nv)
        mj.mj_forward(m, d)
        f = lambda x: torch.tensor(np.array(x), dtype=torch.float32)[None]
        return d, self.body.read(f(d.qpos), f(d.qvel))

    # The policy must never receive the board's true state.
    def test_policy_input_ignores_board(self):
        _, s = self.scrambled()
        before = torch.randn(1, 29)
        o = self.task.observe(s, before, noisy=False)
        self.assertEqual(o.shape[-1], OBS)
        moved = s._replace(**{k: torch.randn_like(getattr(s, k)) for k in ("bp", "bR", "bv", "bw", "tq", "tqd")})
        torch.testing.assert_close(self.task.observe(moved, before, noisy=False), o, rtol=0, atol=0)
        # Also check nothing leaks through the robot's position or drift over the ground, which no sensor measures.
        moved = s._replace(p=s.p + 3, v=s.v + 2)
        torch.testing.assert_close(self.task.observe(moved, before, noisy=False), o, rtol=0, atol=0)

    def test_policy_input_has_no_gradient_from_board(self):
        _, s = self.scrambled()
        s = s.map(lambda x: x.detach().requires_grad_())
        self.task.observe(s, torch.zeros(1, 29)).square().sum().backward()
        for k in ("bp", "bR", "bv", "bw", "tq", "tqd", "p", "v"):
            self.assertIsNone(getattr(s, k).grad, k)
        self.assertGreater(s.q.grad.abs().sum(), 0)

    def test_training_policy_input_ignores_board(self):
        """The same check through the environment the policy trains in, history and reference included."""
        views = []
        for kick in (False, True):
            torch.manual_seed(5)
            env = Env(self.task, 4, native=True, copies=2)
            env.f[:] = 40
            if kick:
                q, v = env.sim.qpos.clone(), env.sim.qvel.clone()
                q[:, self.body.bq:self.body.bq + 3] += torch.randn(4, 3)
                v[:, self.body.bv:self.body.bv + 6] += torch.randn(4, 6)
                env.sim.write(torch.ones(4, dtype=torch.bool), q, v)
            torch.manual_seed(6)
            env.reset(torch.zeros(4, dtype=torch.bool))
            views.append((env.history.clone(), env.ref.goal[env.f], env.ref.act[env.f]))
        for a, b in zip(*views):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_deployed_policy_ignores_board(self):
        out = self.smoke("wm", 3)
        file = torch.load(out / "policy.pt", weights_only=False)
        d, _ = self.scrambled()
        acts = []
        for shift in (0, 1):
            control = Controller(file, self.body)
            for k in range(3):
                e = mj.MjData(self.body.m)
                e.qpos[:], e.qvel[:] = d.qpos, d.qvel
                if shift:
                    e.qpos[:self.body.rq] += np.random.default_rng(k).normal(size=self.body.rq)
                    e.qvel[:self.body.rv] += np.random.default_rng(k).normal(size=self.body.rv)
                    e.qpos[self.body.rq:self.body.rq + 3] += 1
                    mj.mj_forward(self.body.m, e)
                acts.append(control(e))
        np.testing.assert_array_equal(np.array(acts[:3]), np.array(acts[3:]))

    def test_no_shortcuts(self):
        self.assertEqual(self.body.m.neq, 0)
        for path in Path("src/train").glob("*.py"):
            # The one outside force allowed is a shove on the robot's chest. test_shoves checks that nothing else gets one.
            text = "\n".join(x for x in path.read_text().split("\n") if not ("xfrc_applied" in x and ("[self.torso, :3]" in x or 'body("g1_torso_link").id, :3]' in x)))
            for word in ("Rider(", "steady(", "xfrc_applied", "qfrc_applied", "mj_applyFT"):
                self.assertNotIn(word, text, path.name)

    # Geometry.
    def test_kinematics_match_mujoco(self):
        m, (d, s) = self.body.m, self.scrambled()
        P, R, V, W = (x[0].numpy() for x in self.body.fk(s, self.body.track_plan))
        for i, name in enumerate(TRACKED):
            b, vel = m.body("g1_" + name).id, np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, b, vel, 0)
            for a, c in ((P[i], d.xpos[b]), (R[i], d.xmat[b].reshape(3, 3)), (V[i], vel[3:]), (W[i], vel[:3])):
                np.testing.assert_allclose(a, c, atol=2e-6)
        deck = d.body("board").xmat.reshape(3, 3)
        foot = [(d.site(n).xpos - d.body("board").xpos) @ deck for n in ("g1_left_foot", "g1_right_foot")]
        np.testing.assert_allclose(self.body.feet(s)[0][0].numpy(), foot, atol=1e-6)
        ground = m.geom("ground").id
        far = lambda *names: min(mj.mj_geomDistance(m, d, ground, m.geom(n).id, 10., None) for n in names)
        gap = [far("tail"), far("nose"), far("rear_left", "rear_left_shoulder"), far("front_right", "front_right_shoulder")]
        np.testing.assert_allclose(self.body.heights(s)[0, [0, 1, 2, 5]].numpy(), gap, atol=1e-3)

    def test_rotations(self):
        v = torch.randn(200, 3, dtype=torch.float64)
        v *= (3 / v.norm(dim=-1, keepdim=True)).clamp(max=1)  # Turns beyond half a circle come back the short way.
        torch.testing.assert_close(log(exp(v)), v)
        torch.testing.assert_close(quat_mat(mat_quat(exp(4 * v))), exp(4 * v))
        q, R = np.empty(4), np.empty(9)
        for x in v[:20].numpy():
            mj.mju_axisAngle2Quat(q, x / np.linalg.norm(x), np.linalg.norm(x))
            mj.mju_quat2Mat(R, q)
            np.testing.assert_allclose(exp(torch.tensor(x)).numpy().ravel(), R, atol=1e-12)
            np.testing.assert_allclose(quat_mat(torch.tensor(q)).numpy().ravel(), R, atol=1e-12)

    def test_state_round_trips(self):
        s = self.ref.S
        for a, b, c in zip(s, unflat(flat(s)), self.body.read(*self.body.arrays(s))):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c, atol=2e-5, rtol=1e-5)

    def test_world_model_integration(self):
        """Feeding the true targets back must land exactly on the simulator's next state."""
        env = Env(self.task, 8, native=True, copies=2)
        world = World(self.task.feature_dim, 6)
        for k in range(12):
            step = env.step(self.ref.act[env.f] + .3 * torch.randn(8, 29))
        s, n = (step[k].map(torch.Tensor.double) for k in ("s", "n"))
        for a, b in zip(world.integrate(s, world.targets(s, n)), n):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-6)
        rest, still = world.targets(s, n)[:, 12:41].abs().mean(), world.difference(s, n)[:, 12:41].abs().mean()
        self.assertLess(rest, .5 * still)  # Coasting explains most joint motion, so 32 substeps are weighted right.

    # Task.
    def test_reference_earns_full_reward(self):
        refs = [self.ref] + ([Ref(REAL, self.body)] if REAL.exists() else [])
        for r in refs:
            t, f = Task(self.body, r), torch.arange(r.T)
            args = (r.act[(f - 1).clamp(min=0)], r.act[(f - 2).clamp(min=0)])
            self.assertGreater(t.reward(r.S, r.on, f, *args).min() / STEP, .97)
            quiet = r.on.clone()
            quiet[:, TAIL] = 0  # The same trick with no tail strike must pay clearly less.
            self.assertGreater((t.reward(r.S, r.on, f, *args) - t.reward(r.S, quiet, f, *args)).sum(), STEP)
            self.assertFalse(t.over(r.S, r.on, f).any())
            self.assertLess(t.fading(r.S, r.on, f).max(), .03)
            self.assertLess(r.outside, 1e-6)

    @unittest.skipUnless(TRE.exists(), "Write it with src.tre_plan")
    def test_tre_flip_reference(self):
        """The approved motion must be trackable: high reward, never lost, and one step early or late must still count as on course."""
        raw = dict(np.load(TRE))
        r = Ref(raw, self.body)
        self.assertGreater(r.speed, .5)  # It must still roll forward after landing.
        t, f = Task(self.body, r), torch.arange(r.T)
        self.assertTrue(r.turns)
        args = (r.act[(f - 1).clamp(min=0)], r.act[(f - 2).clamp(min=0)])
        rolling = ~t.landed | (r.S.bv[:, 0] > ROLL)  # The plan nearly stops the board for five steps after landing, and that costs.
        self.assertLess((~rolling).sum(), 6)
        self.assertGreater(t.reward(r.S, r.on, f, *args)[rolling].min() / STEP, .8)
        self.assertFalse(t.over(r.S, r.on, f).any())
        s = r.S.map(lambda x: x.clone().requires_grad_())  # Exactly on course is where a square root can fail.
        t.fading(s, r.on, f).sum().backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in s if x.grad is not None))
        late = (f - 1).clamp(min=0)
        self.assertFalse(t.over(r.S.map(lambda x: x[late]), r.on[late], f).any())
        still = r.S.map(lambda x: x[0].expand_as(x))  # A board that never turns is lost.
        self.assertTrue(t.over(still, r.on, f)[r.pop + 4:r.catch].any())
        planned = np.isfinite(raw["target"]).all(1).nonzero()[0]
        torch.testing.assert_close(t.target(r.act[planned]), torch.tensor(raw["target"][planned], dtype=torch.float32), atol=2e-5, rtol=1e-5)

    @unittest.skipUnless(TRE.exists(), "Write it with src.tre_plan")
    def test_two_tricks_at_once(self):
        """Joined clips must score each trick as it would score alone, and no attempt may run from one trick into the other."""
        both = Refs([make(), dict(np.load(TRE))], self.body)
        t, f = Task(self.body, both), torch.arange(both.T)
        a = both.begin[1]
        self.assertEqual(both.tricks, ["ollie", "tre flip"])
        self.assertEqual((int(both.next[a - 1]), int(both.next[-1])), (a - 1, both.T - 1))
        before = torch.maximum(f - 1, torch.where(f < a, 0, a))
        args = (both.act[before], both.act[torch.maximum(before - 1, torch.where(f < a, 0, a))])
        rolling = ~t.landed | (both.S.bv[:, 0] > ROLL)
        self.assertGreater(t.reward(both.S, both.on, f, *args)[rolling].min() / STEP, .8)
        self.assertFalse(t.over(both.S, both.on, f).any())
        env = Env(t, 8, native=True, seed=0, copies=2, varied=False, probes=4)
        for _ in range(60):
            step = env.step(both.act[env.f])
            self.assertTrue(((step["f"] < a) == (env.trick == 0)).all())
            self.assertTrue(((env.f < a) == (env.trick == 0)).all())
        self.assertEqual(Env(t, 9, native=True, seed=0, copies=2, varied=False, shares=(1, 2)).trick.tolist(), [0, 1, 1] * 3)
        self.assertEqual(env.report()["groups"], ["explore ollie", "explore tre flip", "probe ollie", "probe tre flip"])

    def test_shaking_costs_more_while_riding(self):
        t, r = self.task, self.ref
        f = torch.tensor([20, r.pop])
        cost = lambda a: t.reward(r.S.map(lambda x: x[f]), r.on[f], f, a, r.act[f - 2], parts=True)[2]["action_rate"]
        ride, pop = cost(r.act[f - 1] + .2) - cost(r.act[f - 1])
        self.assertGreater(ride, 5 * pop)

    def test_a_bouncing_foot_costs_after_landing_only(self):
        t, r = self.task, self.ref
        f, touch = torch.tensor([r.pop + 3, r.land + 4]), r.on.clone()
        touch[:, FRONT] = 0
        air, landed = t.reward(r.S.map(lambda x: x[f]), touch[f], f, r.act[f - 1], r.act[f - 2], parts=True)[2]["loose_foot"]
        self.assertEqual(air, 0)
        self.assertGreater(landed, 1)

    @unittest.skipUnless(TRE.exists(), "Write it with src.tre_plan")
    def test_landing_asks_for_planted_feet_and_a_rolling_board(self):
        """The planned tre flip hops its front foot and nearly stops the board just after landing. Copying that must not pay."""
        r = Refs([make(), dict(np.load(TRE))], self.body)
        t = Task(self.body, r)
        for k, part in enumerate(r.parts):
            self.assertTrue(part.on_lo[part.land + 4:, [FRONT, REAR]].all(), part.trick)
            self.assertFalse(part.on_lo[part.pop + 3:part.catch - 2, [FRONT, REAR]].any(), part.trick)
            f = r.begin[k] + torch.tensor([part.land - 4, part.land + 6])
            s = r.S.map(lambda x: x[f])
            pay = lambda v: t.reward(s._replace(bv=s.bv * 0 + torch.tensor([v, 0, 0])), r.on[f], f, r.act[f - 1], r.act[f - 2], parts=True)
            self.assertEqual(pay(1.)[2]["stall"].tolist(), [0, 0])
            air, landed = pay(0.)[2]["stall"]
            self.assertEqual(float(air), 0)
            self.assertGreater(float(landed), 1)
            self.assertGreater(float(pay(-1.)[0][1]), 0)  # Still better than ending the attempt.

    def test_reward_ignores_place_and_direction(self):
        _, s = self.scrambled()
        turn = exp(torch.tensor([0., 0, 1.1]))
        spun = State(*(mm(turn, x) if x.shape[-2:] == (3, 3) else x @ turn.T if n in ("p", "v", "w", "bp", "bv", "bw") else x
                       for n, x in zip(State._fields, s)))
        spun = spun._replace(p=spun.p + torch.tensor([5., -3, 0]), bp=spun.bp + torch.tensor([5., -3, 0]))
        torch.testing.assert_close(self.task.features(spun), self.task.features(s), atol=2e-4, rtol=1e-4)

    def test_lost_attempts_end(self):
        r, t = self.ref, self.task
        f = torch.tensor([r.pop + 7])
        s, on = r.S.map(lambda x: x[f]), r.on[f]
        self.assertFalse(t.over(s, on, f).item())
        flip = exp(torch.tensor([np.pi, 0, 0], dtype=torch.float32))
        bad = {"missed pop": s._replace(bp=s.bp - torch.tensor([0, 0, r.miss + .02])), "fallen": s._replace(p=s.p - torch.tensor([0, 0, .3])),
               "board gone": s._replace(bp=s.bp + torch.tensor([.4, 0, 0])), "upside down": s._replace(bR=mm(s.bR, flip))}
        for name, x in bad.items():
            with self.subTest(name):
                self.assertTrue(t.over(x, on, f).item())
                self.assertGreater(t.fading(x, on, f).item(), .5)
        # A manual, nose up at 35 degrees with the rear wheels still rolling, is not a pop.
        nose = exp(torch.tensor([0, -np.deg2rad(35), 0], dtype=torch.float32))
        manual = s._replace(bR=nose[None], bp=s.bp * torch.tensor([1., 1, 0]) + torch.tensor([0, 0, .188]))
        self.assertLess(self.body.heights(manual).amin().abs(), .006)
        self.assertTrue(t.lost(manual, on, f)[0, 5] > 0)
        on = on.clone()
        on[:, FOOT_GROUND] = 1
        self.assertTrue(t.over(s, on, f).item())

    def test_starts(self):
        rng, m = np.random.default_rng(0), self.body.m
        d = mj.MjData(m)
        for f in range(0, self.ref.clip, 9):
            q, v, change = self.ref.start(f, rng)
            self.assertLess(change["overlap"], .001)
            d.qpos[:], d.qvel[:] = q, v
            mj.mj_forward(m, d)
            bits = self.body.table[d.contact.geom[:, 0], d.contact.geom[:, 1]]
            self.assertGreater(np.array(d.contact.dist)[bits != 0].min(initial=0), -.0015)
        env = Env(self.task, 400, native=True, copies=1, varied=False)
        frames = torch.cat([env.frames()[~env.probe] for _ in range(20)])
        self.assertGreater((frames == 0).float().mean(), .24)
        self.assertTrue((env.f[env.probe] == 0).all())

    # Simulators.
    def test_contact_flags_match_the_scorer(self):
        """Tail strikes last milliseconds, so compare against the trace that the scorer reads at every physics step."""
        self.follow("tail strike", 12, "tail_ground")

    def test_short_foot_skips_are_seen(self):
        """A foot that leaves the deck and returns within one step still touches it, so only its share of the step tells."""
        shares = self.follow("nose-high landing", 12, "front_foot")
        self.assertTrue(((shares > 0) & (shares < 1)).any())

    def follow(self, scene, steps, column):
        q, v, target, _ = scenes(self.body)[scene]
        t = trial(Start(self.body, self.body.m, q, v), lambda d: target, 0., steps * SUBSTEPS / HZ)
        sim, one = NativeSim(self.body, 1), torch.ones(1, dtype=torch.bool)
        f = lambda x: torch.tensor(x, dtype=torch.float64)[None]
        sim.qpos, sim.qvel = sim.qpos.double(), sim.qvel.double()
        sim.write(one, f(q), f(v))
        columns, shares = ("front_foot", "rear_foot", "foot_ground", "body_ground", "tail_ground", "wheels", "deck_ground"), []
        for k in range(steps):
            sim.step(f(target), f(target))
            rows = t[k * SUBSTEPS:(k + 1) * SUBSTEPS]
            self.assertEqual([bool(rows[c].any()) for c in columns], sim.flags[0].tolist(), f"step {k}")
            shares.append([rows[c].mean() for c in ("front_foot", "rear_foot")])
            np.testing.assert_allclose(sim.planted[0], shares[-1], atol=1e-6, err_msg=f"step {k}")
        self.assertTrue(t[column].any())
        return np.array(shares)

    def test_warp_matches_native(self):
        names = ["roll", "tail strike", "nose-high landing"]
        cases = [scenes(self.body)[n] for n in names] * 2
        x = sample_variants(6, 3)
        x[0] = [.9, 1, 1, 1, 1, 6]  # Nominal, but with a late motor command.
        q, v, target = (torch.tensor(np.stack([c[i] for c in cases]), dtype=torch.float32) for i in range(3))
        sims = WarpSim(self.body, 6, x), NativeSim(self.body, 6, x)
        self.assertEqual(sims[0].varied, sorted(set(sims[0].varied) | {"geom_friction", "jnt_stiffness", "body_mass", "actuator_gainprm"}))
        for s in sims:
            s.write(torch.ones(6, dtype=torch.bool), q, v)
        seen = torch.zeros(len(FLAGS), dtype=torch.bool)
        for _ in range(6):
            for s in sims:
                s.step(target, target + .05)
            a, b = (self.body.read(s.qpos, s.qvel) for s in sims)
            torch.testing.assert_close(a.bp, b.bp, atol=2e-3, rtol=0)
            torch.testing.assert_close(a.q, b.q, atol=5e-3, rtol=0)
            torch.testing.assert_close(sims[0].flags, sims[1].flags)
            torch.testing.assert_close(sims[0].planted, sims[1].planted, atol=2 / SUBSTEPS, rtol=0)
            seen |= sims[1].flags.any(0)
        self.assertTrue(seen[[FRONT, REAR, TAIL, WHEEL]].all())
        self.assertFalse(sims[0].overflow.any())
        kept = sims[0].qpos.clone()
        sims[0].write(torch.tensor([True] + [False] * 5), q, v)
        torch.testing.assert_close(sims[0].qpos[1:], kept[1:], rtol=0, atol=0)
        torch.testing.assert_close(sims[0].qpos[0], q[0], rtol=0, atol=0)

    # Learning.
    def smoke(self, algo, iterations, *extra):
        out = self.dir / algo
        train(arguments(["--algo", algo, "--out", str(out), "--ref", str(self.dir / "ref.npz"), "--iterations", str(iterations), *SMALL, *extra]))
        return out

    def test_shoves(self):
        """A shove must move both simulators alike, spare the probe worlds, and be hidden from the learned dynamics."""
        sims = WarpSim(self.body, 2), NativeSim(self.body, 2)
        still = self.body.q0 + self.body.load
        start = torch.tensor(self.body.start, dtype=torch.float32).repeat(2, 1)
        for s in sims:
            s.write(torch.ones(2, dtype=torch.bool), start, torch.zeros(2, self.body.m.nv))
            s.shove[1] = torch.tensor([0., 40., 0.])
            for _ in range(5):
                s.step(still.expand(2, 29), still.expand(2, 29))
        a, b = (self.body.read(s.qpos, s.qvel) for s in sims)
        torch.testing.assert_close(a.v, b.v, atol=5e-3, rtol=0)
        for forces in (sims[0].d.xfrc_applied.numpy(), np.array([d.xfrc_applied for d in sims[1].data])):
            only = np.zeros_like(forces)
            only[1, self.body.m.body("g1_torso_link").id, 1] = 40
            np.testing.assert_array_equal(forces, only)  # Nothing on the board, and no twist.
        self.assertGreater(float(b.v[1, 1] - b.v[0, 1]), .03)
        env = Env(self.task, 12, native=True, seed=0, copies=2, varied=False, probes=4, shoves=10.)
        seen = torch.zeros(12, dtype=torch.bool)
        for _ in range(20):
            step = env.step(self.ref.act[env.f])
            on = env.pushed > 0
            seen |= on
            self.assertFalse((step["ok"] & on).any())
            self.assertTrue(((env.sim.shove.norm(dim=-1) > 9.9) == on).all())
        self.assertFalse(seen[env.probe].any())
        self.assertTrue(seen.any())

    def test_gradients_reach_the_policy(self):
        args = arguments(["--out", str(self.dir), *SMALL])
        t = WorldTrainer(Env(self.task, 8, native=True, copies=2), args)
        for _ in range(5):
            t.learn_world()
        world = [p.clone() for p in t.wm.parameters()]
        policy = [p.clone() for p in t.pi.parameters()]
        out = t.learn_policy()
        self.assertTrue(torch.isfinite(out["pi_grad"]) and out["pi_grad"] > 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in t.pi.parameters()))
        self.assertTrue(any((a != b).any() for a, b in zip(policy, t.pi.parameters())))
        self.assertTrue(all((a == b).all() for a, b in zip(world, t.wm.parameters())))  # Only its own loss may change it.

    def test_a_trained_policy_is_kept_safe(self):
        args = arguments(["--out", str(self.dir), *SMALL, "--keep", "1000", "--wm-first", "1", "--critic-first", "2"])
        t = WorldTrainer(Env(self.task, 8, native=True, copies=2), args)
        copy_of = lambda net: [p.clone() for p in net.parameters()]
        same = lambda net, old: all((a == b).all() for a, b in zip(old, net.parameters()))
        policy, critic = copy_of(t.pi), copy_of(t.critic)
        for _ in range(3):  # The world model alone, then twice with the critic.
            t.iterate()
        self.assertTrue(same(t.pi, policy) and not same(t.critic, critic))
        t.iterate()
        self.assertFalse(same(t.pi, policy))
        self.assertNotIn("old", t.parts())
        t.remember()
        self.assertIn("old", t.parts())
        old = copy_of(t.old)
        with torch.no_grad():  # Once it has strayed on flat ground, a strong pull brings it back.
            t.pi.dec[-1].bias += .3
        drift = [float(t.learn_policy()["drift"]) for _ in range(40)]
        self.assertGreater(drift[0], 1.)
        self.assertLess(drift[-1], .5 * drift[0])
        self.assertTrue(same(t.old, old))
        self.assertEqual(float(t.flat.mean()), 1.)  # This clip is on flat ground.

    def test_windows_stop_at_episode_ends(self):
        args = arguments(["--out", str(self.dir), *SMALL])
        t = WorldTrainer(Env(self.task, 8, native=True, copies=2), args)
        t.collect(40)
        w = t.buffer.windows(500, 8)
        self.assertGreater(w["done"][:, :-1].sum(), 0)
        for done, mask in zip(w["done"], w["mask"]):
            ends = done.nonzero().flatten()
            self.assertEqual(int(mask.sum()), 8 if len(ends) == 0 else int(ends[0]) + 1)

    def test_runs_resume_and_replay(self):
        for algo in ("wm", "ppo"):
            with self.subTest(algo):
                out = self.smoke(algo, 4)
                self.assertEqual(torch.load(out / "last.pt", weights_only=False)["iteration"], 4)
                self.smoke(algo, 6, "--resume")
                self.assertEqual(torch.load(out / "last.pt", weights_only=False)["iteration"], 6)
                self.assertIn("resumed at iteration 4", (out / "log.txt").read_text())
                result, replay = attempt(out / "policy.pt", 0, seconds=.4)
                self.assertNotEqual(result["result"], "ollie")
                self.assertEqual(replay["qpos"].shape, (20, self.body.m.nq))
        parts = lambda path: torch.load(path, weights_only=False)["parts"]
        first = self.dir / "first.pt"  # What the policy knew before it was asked to learn more, and keep, twice over.
        first.write_bytes((self.dir / "wm" / "last.pt").read_bytes())
        for _ in range(2):
            source = self.dir / "source.pt"
            source.write_bytes((self.dir / "wm" / "last.pt").read_bytes())
            self.smoke("wm", 4, "--init", str(source), "--keep", "1")
        for k, x in parts(self.dir / "wm" / "last.pt")["old"].items():
            torch.testing.assert_close(x, parts(first)["ema"][k])
        lines = []
        check(self.dir / "wm" / "last.pt", worlds=8, steps=60, say=lines.append)
        self.assertTrue(any(line.startswith("riding") for line in lines))


if __name__ == "__main__":
    unittest.main()
