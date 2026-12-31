"""Run the code-only ollie or compare paired starts against the current M4 network."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from src.events import flight, score
from src.g1 import build
from src.ride import HZ, trial
from .policy import Ollie

CHECKPOINT = Path(__file__).parents[2] / "runs/m4/ollie_policy.npz"
HERE = Path(__file__).parent


class Simulation:
    def __init__(self, start=None, disturbed=False, *, tiny=False):
        self.model = m = build()
        self.board = m.body("board").id
        self.pelvis = m.body("g1_pelvis").id
        self.board_v = m.joint("deck").dofadr[0]
        self.robot_q = m.jnt_qposadr[m.body_jntadr[self.pelvis]]
        self.robot_v = m.body_dofadr[self.pelvis]
        joint = m.actuator_trnid[:, 0]
        self.qadr, self.vadr = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        if tiny:
            from .tiny import ollie
            self.policy = ollie
        else:
            self.policy = Ollie()
        self.push = None
        self.noise = None
        self.wait = .6
        if start is None:
            with np.load(HERE / "start.npz") as z:
                self.initial = z["q"], z["v"]
            return

        # Only the two arrays of initial conditions are shared with M4.
        with np.load(CHECKPOINT) as z:
            self.initial = z["starts_q"][start], z["starts_v"][start]
        rng = np.random.default_rng(5000 + start)
        self.wait = rng.uniform(0, 4)
        if disturbed:
            # Draw in exactly the same order as src.skate.one.
            self.noise = np.random.default_rng(9000 + start)
            m.geom_friction[m.geom_priority == 1, 0] = rng.uniform(.7, 1.1)
            for name in ("front_pivot", "rear_pivot"):
                k = rng.uniform(.75, 1.35)
                m.jnt_stiffness[m.joint(name).id] *= k
                m.dof_damping[m.joint(name).dofadr[0]] *= k
            k = rng.uniform(.92, 1.08)
            m.actuator_gainprm[:, 0] *= k
            m.actuator_biasprm[:, 1] *= k
            angle = rng.uniform(0, 2 * np.pi)
            when = rng.choice([rng.uniform(0, max(self.wait, .1)), self.wait + 1.3 + rng.uniform(.6, 1.5)])
            self.push = when, .1, rng.uniform(20, 40) * np.array([np.cos(angle), np.sin(angle), 0])

    def start(self, d, speed=0.):
        mj.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.initial
        self.ticks = -1

    def act(self, d):
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[self.robot_q + 3:self.robot_q + 7])
        gravity = -rot[6:]
        gyro = d.qvel[self.robot_v + 3:self.robot_v + 6].copy()
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        if self.noise is not None:
            noise = self.noise.uniform(-1, 1, 95)
            q += .01 * noise[:29]
            qd += .5 * noise[29:58]
            gyro += .2 * noise[58:61]
            gravity += .05 * noise[61:64]
        if d.time >= self.wait:
            self.ticks += 1
        return np.clip(self.policy(q, qd, gyro, gravity, self.ticks), *self.model.actuator_ctrlrange.T)

    def run(self):
        t = trial(self, self.act, 0., self.wait + 1.62 + 5., push=self.push)
        after = t[t.time_s > self.wait]
        down = t.foot_ground | t.body_ground
        result = "fell before the cue" if down[t.time_s <= self.wait].any() else score(after)
        air = flight(after)
        gap = after.gap_m[slice(*air)].max() if air is not None else 0.
        duration = (air[1] - air[0]) / HZ if air is not None else 0.
        return result, bool(down.any()), float(gap), float(duration), self.wait


def attempt(job):
    kind, i, disturbed = job
    if kind == "network":
        from src.skate import one
        result, fell, gap, duration, wait = one((CHECKPOINT, i, disturbed))[:5]
    else:
        result, fell, gap, duration, wait = Simulation(i, disturbed, tiny=kind == "tiny").run()
    return dict(method=kind, start=i, disturbed=disturbed, wait_s=round(wait, 5), result=result,
                still_up=result == "ollie" and not fell, clearance_cm=round(100 * gap, 2), airtime_ms=round(duration * 1000, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=0, help="number of starts per condition")
    parser.add_argument("--tiny", action="store_true", help="score just the single-file policy on the same starts")
    parser.add_argument("--first", type=int, default=400)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.pairs:
        print(attempt(("tiny" if args.tiny else "code", None, False)))
        return
    methods = ("tiny",) if args.tiny else ("code", "network")
    jobs = [(kind, args.first + i + disturbed * args.pairs, disturbed)
            for disturbed in (False, True) for kind in methods for i in range(args.pairs)]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(attempt, jobs))
    for i in range(0, len(rows), args.pairs):
        group = rows[i:i + args.pairs]
        print(group[0]["method"], "disturbed" if group[0]["disturbed"] else "normal",
              Counter(r["result"] for r in group), "still up", sum(r["still_up"] for r in group))
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
