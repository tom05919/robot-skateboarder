"""Many robots and boards at once. WarpSim runs on a GPU, NativeSim steps ordinary MuJoCo in threads on a CPU.

Both hold one motor target per 20 ms control step, take 32 physics steps, and record which contacts happened at any
of them. Run this file to compare the two from identical states and targets.
"""

import argparse
import copy
import dataclasses
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
import torch

from .body import FLAGS, FRONT, REAR, SUBSTEPS, Body

# Each world keeps one physical variant. Scales, except friction (absolute) and delay (physics steps, 0.6 ms each).
RANGES = {"friction": (.7, 1.1), "trucks": (.75, 1.35), "board_mass": (.9, 1.1), "kp": (.92, 1.08), "kd": (.9, 1.1), "delay": (0, 8)}
NOMINAL = np.array([.9, 1, 1, 1, 1, 0], np.float32)
VARIANTS = 128


def vary(base, x):
    """A native model with one set of physical changes, with MuJoCo's derived constants recomputed."""
    m = copy.copy(base)
    friction, trucks, mass, kp, kd, _ = x
    feet = [g for g in range(m.ngeom) if m.geom_priority[g] == 1]  # Shoes decide the friction of everything they touch.
    m.geom_friction[feet, 0] = friction
    for name in ("front_pivot", "rear_pivot"):
        m.jnt_stiffness[m.joint(name).id] *= trucks
        m.dof_damping[m.joint(name).dofadr[0]] *= trucks
    parts = m.body_rootid == m.body("board").id
    m.body_mass[parts] *= mass
    m.body_inertia[parts] *= mass
    m.actuator_gainprm[:, 0] *= kp
    m.actuator_biasprm[:, 1] *= kp
    m.actuator_biasprm[:, 2] *= kd
    mj.mj_setConst(m, mj.MjData(m))
    return m


def sample_variants(n, seed=0):
    """Rows of physical changes. The first is always nominal."""
    lo, hi = np.array(list(RANGES.values()), np.float32).T
    x = np.random.default_rng(seed).uniform(lo, hi, (n, len(lo))).astype(np.float32)
    x[:, 5] = np.round(x[:, 5])
    x[0] = NOMINAL
    return x


class NativeSim:
    def __init__(self, body, n, variants=None, threads=4, **_):
        self.body, self.n, self.device = body, n, "cpu"
        x = NOMINAL[None] if variants is None else variants
        self.models = [vary(body.m, v) for v in x]
        self.pick = np.arange(n) % len(x)
        self.xi = torch.tensor(x[self.pick])
        self.data = [mj.MjData(self.models[k]) for k in self.pick]
        self.qpos, self.qvel = torch.zeros(n, body.m.nq), torch.zeros(n, body.m.nv)
        self.flags = torch.zeros(n, len(FLAGS), dtype=torch.bool)
        self.planted = torch.zeros(n, 2)  # Share of the last control step that the front and rear foot were on the board.
        self.torso, self.shove = body.m.body("g1_torso_link").id, torch.zeros(n, 3)  # Newtons on the chest, held until changed.
        self.pool, self.threads = ThreadPoolExecutor(threads), threads
        self.overflow, self.used, self.slots = torch.zeros(n, dtype=torch.int32), torch.zeros(1), 1

    def write(self, mask, qpos, qvel):
        for i in mask.nonzero().flatten().tolist():
            d = self.data[i]
            mj.mj_resetData(self.models[self.pick[i]], d)
            d.qpos[:], d.qvel[:] = qpos[i].numpy(), qvel[i].numpy()
            self.qpos[i], self.qvel[i] = qpos[i], qvel[i]

    def _run(self, rows, target, before):
        table = self.body.table
        for i in rows:
            m, d, bits, late, on = self.models[self.pick[i]], self.data[i], 0, int(self.xi[i, 5]), np.zeros(2)
            for k in range(SUBSTEPS):
                if k == 0:
                    d.ctrl[:] = before[i] if late else target[i]
                    d.xfrc_applied[self.torso, :3] = self.shove[i].numpy()
                elif k == late:
                    d.ctrl[:] = target[i]
                mj.mj_step(m, d)
                if d.ncon:
                    g = d.contact.geom
                    now = int(np.bitwise_or.reduce(table[g[:, 0], g[:, 1]]))
                    bits |= now
                    on += now >> FRONT & 1, now >> REAR & 1
            self.qpos[i], self.qvel[i] = torch.from_numpy(d.qpos), torch.from_numpy(d.qvel)
            self.planted[i] = torch.from_numpy(on / SUBSTEPS)
            for k in range(len(FLAGS)):
                self.flags[i, k] = bool(bits >> k & 1)

    def step(self, target, before):
        target, before = target.numpy(), before.numpy()
        jobs = [self.pool.submit(self._run, range(k, self.n, self.threads), target, before) for k in range(self.threads)]
        for j in jobs:
            j.result()


class WarpSim:
    def __init__(self, body, n, variants=None, contacts=96, rows=320, convex=None, **_):
        import mujoco_warp as mjw
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING
        self.body, self.n, self.device, self.wp, self.mjw = body, n, str(body.device), wp, mjw
        x = NOMINAL[None] if variants is None else variants
        pick = np.arange(n) % len(x)
        with wp.ScopedDevice(self.device):
            self.m, self.varied = self._model(body.m, [vary(body.m, v) for v in x], pick)
            self.m.opt.warn_overflow = False  # Counted in `overflow` instead of printed by every world.
            self.d = d = mjw.make_data(body.m, nworld=n, nconmax=contacts, njmax=rows, nccdmax=min(convex or (48 if body.stairs else 16), contacts))  # Wheels on a step need the general solver, wheels on flat ground do not.
            self.xi = torch.tensor(x[pick], device=self.device)
            self.late = wp.array(x[pick][:, 5].astype(np.int32), dtype=wp.int32)
            self.table = wp.array(body.table, dtype=wp.int32)
            self.bits, self.now, self.tick, self.most = (wp.zeros(k, dtype=wp.int32) for k in (n, n, 1, 1))
            self.on = wp.zeros((n, 2), dtype=wp.int32)
            self.target, self.before = wp.zeros((n, 29), dtype=wp.float32), wp.zeros((n, 29), dtype=wp.float32)
            t = wp.to_torch
            self.qpos, self.qvel, self.warm = t(d.qpos), t(d.qvel), t(d.qacc_warmstart)
            self.overflow, self.niter, self._t, self._b = t(d.overflow), t(d.solver_niter), t(self.target), t(self.before)
            self._bits, self._on, self.used, self.slots = t(self.bits), t(self.on), t(self.most), d.naconmax
            self.shift = torch.arange(len(FLAGS), device=self.device)
            self.shove = t(d.xfrc_applied)[:, body.m.body("g1_torso_link").id, :3]  # Newtons on the chest, held until changed.
            self._kernels()
            self.qpos[:] = torch.tensor(body.start, dtype=torch.float32, device=self.device)
            self.graph = None
            if self.device.startswith("cuda"):
                self._substep()  # Compile everything before recording.
                with wp.ScopedCapture() as record:
                    self._substep()
                self.graph = record.graph

    def _model(self, base, models, pick):
        """Find every array that any variant changed, derived constants included, and give it one row per world."""
        rows = {}
        nominal = self.mjw.put_model(base)
        batched = [f.name for f in dataclasses.fields(type(nominal)) if (getattr(f.type, "shape", None) or ("",))[0] == "*"]
        assert "geom_friction" in batched and "body_mass" in batched
        for name in batched:
            if hasattr(base, name):
                stack = np.stack([np.array(getattr(m, name)) for m in models])
                if (stack != np.array(getattr(base, name))).any():
                    rows[name] = stack
        m = self.mjw.put_model(base, batch_sizes={k: len(pick) for k in rows})
        for name, stack in rows.items():
            a = getattr(m, name)
            old = a.numpy()
            a.assign(stack[pick].reshape(old.shape).astype(old.dtype))
        return m, sorted(rows)

    def _kernels(self):
        wp = self.wp

        @wp.kernel(enable_backward=False)
        def hold(tick: wp.array(dtype=int), late: wp.array(dtype=int), target: wp.array2d(dtype=float), before: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float)):
            w, i = wp.tid()
            if tick[0] < late[w]:
                ctrl[w, i] = before[w, i]
            else:
                ctrl[w, i] = target[w, i]

        @wp.kernel(enable_backward=False)
        def touch(count: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int),
                  table: wp.array2d(dtype=int), bits: wp.array(dtype=int)):
            c = wp.tid()
            if c < count[0]:
                wp.atomic_or(bits, world[c], table[geom[c][0], geom[c][1]])

        @wp.kernel(enable_backward=False)
        def gather(now: wp.array(dtype=int), bits: wp.array(dtype=int), on: wp.array2d(dtype=int)):
            w = wp.tid()
            bits[w] = bits[w] | now[w]
            on[w, 0] = on[w, 0] + ((now[w] >> FRONT) & 1)
            on[w, 1] = on[w, 1] + ((now[w] >> REAR) & 1)
            now[w] = 0

        @wp.kernel(enable_backward=False)
        def advance(tick: wp.array(dtype=int), pairs: wp.array(dtype=int), count: wp.array(dtype=int), most: wp.array(dtype=int)):
            tick[0] = tick[0] + 1
            most[0] = wp.max(most[0], wp.max(pairs[0], count[0]))
        self.hold, self.touch, self.gather, self.advance = hold, touch, gather, advance

    def _substep(self):
        wp, d = self.wp, self.d
        wp.launch(self.hold, (self.n, 29), inputs=[self.tick, self.late, self.target, self.before], outputs=[d.ctrl])
        self.mjw.step(self.m, d)
        wp.launch(self.touch, d.naconmax, inputs=[d.nacon, d.contact.geom, d.contact.worldid, self.table], outputs=[self.now])
        wp.launch(self.gather, self.n, inputs=[self.now], outputs=[self.bits, self.on])
        wp.launch(self.advance, 1, inputs=[self.tick, d.ncollision, d.nacon], outputs=[self.most])

    def write(self, mask, qpos, qvel):
        """Start the masked worlds from new states. Everything else in the simulator is recomputed from these arrays."""
        k = mask[:, None]
        self.qpos.copy_(torch.where(k, qpos, self.qpos))
        self.qvel.copy_(torch.where(k, qvel, self.qvel))
        self.warm.masked_fill_(k, 0.)

    def step(self, target, before):
        self._t.copy_(target)
        self._b.copy_(before)
        with self.wp.ScopedDevice(self.device):
            self.bits.zero_(), self.on.zero_(), self.now.zero_(), self.tick.zero_()
            for _ in range(SUBSTEPS):
                self._substep() if self.graph is None else self.wp.capture_launch(self.graph)

    @property
    def flags(self):
        return (self._bits[:, None] >> self.shift & 1).bool()

    @property
    def planted(self):
        return self._on.float() / SUBSTEPS


def make_sim(body, n, variants=None, native=False, **kw):
    return (NativeSim if native else WarpSim)(body, n, variants, **kw)


def scenes(body):
    """Named starts and targets that load the contacts an ollie depends on, with the flags each one must produce."""
    m, s, y = body.m, body.start, np.array([0., 1, 0])
    still, hold = np.zeros(m.nv), (body.q0 + body.load).cpu().numpy()
    roll = still.copy()
    roll[[body.bv, body.rv]], roll[body.wheel_v] = 1., 1 / body.wheel_r

    def pose(lift, rider, axis, angle, base=s):
        q = base.copy()
        q[body.bq + 2] += lift
        q[body.rq + 2] += rider
        mj.mju_axisAngle2Quat(q[body.bq + 3:body.bq + 7], np.array(axis) / np.linalg.norm(axis), angle)
        return q

    def moving(down, turn, rider=0.):
        v = roll.copy()
        v[body.bv + 2], v[body.bv + 3:body.bv + 6], v[body.rv + 2] = down, turn, rider
        return v
    feet = [FLAGS[i] for i in (0, 1, 5)]
    fall = pose(.1, -.5, [1., 0, 0], 2.6)  # Board nearly upside down, rider lying beside it.
    fall[body.rq + 1] += 1
    mj.mju_axisAngle2Quat(fall[body.rq + 3:body.rq + 7], np.array([1., 0, 0]), 1.4)
    return {
        "stand": (s, still, hold, feet), "roll": (s, roll, hold, feet),
        "landing": (pose(.12, .12, y, 0.), roll, hold, feet),
        "nose-high landing": (pose(.17, .30, y, -.35), moving(-1., [0, 0, 0], -1.), hold, feet),
        "tail strike": (pose(.11, .30, y, -.64), moving(-1.5, [0, -5, 0]), hold, ["tail", "wheels"]),
        "off-center strike": (pose(.14, .45, [.25, -1, 0], .70), moving(-1.5, [0, -6, 0]), hold, ["tail", "wheels"]),
        "crash": (fall, moving(-1., [0, 0, 0], -1.), hold, ["body_ground", "deck_ground"]),
    }


def compare(body, steps=20, variants=None, worlds=1):
    """Largest gap between WarpSim and native MuJoCo after each number of control steps, for each scene."""
    out, cases = {}, scenes(body)
    n = len(cases) * worlds
    pick = np.repeat(np.arange(len(cases)), worlds)
    x = np.tile(NOMINAL, (n, 1)) if variants is None else variants[np.arange(n) % len(variants)]
    q, v, target = (torch.tensor(np.stack([list(cases.values())[k][j] for k in pick]), dtype=torch.float32) for j in range(3))
    cpu, dev, everyone = Body("cpu", copy.copy(body.m)), body.device, torch.ones(n, dtype=torch.bool)
    a, b = WarpSim(body, n, x), NativeSim(cpu, n, x)
    a.write(everyone.to(dev), q.to(dev), v.to(dev))
    b.write(everyone, q, v)
    seen, path = torch.zeros(2, n, steps, len(FLAGS), dtype=torch.bool), []
    turn = lambda A, B: torch.rad2deg(torch.sqrt((3 - (A * B).sum((-1, -2))).clamp(min=0)))
    for k in range(steps):
        a.step(target.to(dev), target.to(dev))
        b.step(target, target)
        S, N = cpu.read(a.qpos.cpu(), a.qvel.cpu()), cpu.read(b.qpos, b.qvel)
        path.append(torch.stack([(S.bp - N.bp).norm(dim=-1) * 1000, turn(S.bR, N.bR), (S.p - N.p).norm(dim=-1) * 1000,
                                 turn(S.R, N.R), torch.rad2deg((S.q - N.q).abs().amax(-1)), (S.bv - N.bv).norm(dim=-1)], -1))
        seen[0, :, k], seen[1, :, k] = a.flags.cpu(), b.flags
    path = torch.stack(path, 1)
    for i, name in enumerate(cases):
        rows = torch.tensor(pick == i)
        out[name] = path[rows].amax(0), (seen[0][rows] != seen[1][rows]).any(0).sum(0), seen[1][rows].any(1).any(0)
        missing = [f for f in cases[name][3] if not out[name][2][FLAGS.index(f)]]
        assert not missing, f"{name} never produced {missing}, so it tests nothing"
    out["overflow"] = int((a.overflow != 0).sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--varied", action="store_true", help="give each world its own friction, masses and gains")
    parser.add_argument("--speed", type=int, nargs="*", default=[], help="also time these numbers of worlds")
    args = parser.parse_args()
    body = Body(args.device)
    result = compare(body, args.steps, sample_variants(10, 1) if args.varied else None, 2 if args.varied else 1)
    print("Largest difference between MuJoCo Warp and native MuJoCo from identical starts")
    print(f"{'scene':18} {'steps':>5} {'board mm':>9} {'deg':>8} {'pelvis mm':>10} {'deg':>8} {'joint deg':>10} {'board m/s':>10}")
    overflow = result.pop("overflow")
    for name, (gap, wrong, seen) in result.items():
        for k in sorted({0, 3, 7, args.steps - 1}):
            print(f"{name:18} {k + 1:5} " + " ".join(f"{x:{w}.3f}" for x, w in zip(gap[k].tolist(), (9, 8, 10, 8, 10, 10))))
        print(f"{'':18} contacts seen: {', '.join(f for f, c in zip(FLAGS, seen) if c)}. Steps where a flag differs: "
              + (", ".join(f"{f} {int(c)}" for f, c in zip(FLAGS, wrong) if c) or "none"))
    print(f"Worlds with dropped contacts or constraints: {overflow}")
    for n in args.speed:
        sim = WarpSim(body, n, sample_variants(VARIANTS))
        target = (body.q0 + body.load).expand(n, 29)
        noise = .1 * torch.randn(n, 29, device=body.device)
        for k in range(12):
            if k == 2:
                float(sim.qpos.sum())
                began = time.time()
            sim.step(target + noise, target)
        float(sim.qpos.sum())
        ms = (time.time() - began) / 10 * 1000
        print(f"{n} worlds: {ms:.1f} ms per control step, {n / ms * 1000:.0f} control steps/s, {n * SUBSTEPS / ms / 1000:.2f}M physics "
              f"steps/s, {int(sim.used)} of {sim.slots} contact slots used, "
              f"overflow in {int((sim.overflow != 0).sum())} worlds, solver iterations up to {int(sim.niter.max())}")


if __name__ == "__main__":
    main()
