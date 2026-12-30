"""The learned tricks. Watch them and cue them yourself, or score them on recorded starts.

  .venv/bin/mjpython -m src.skate                 # Space: do the trick. T: other trick. R: start over. S: slow motion. P: shove. Esc: quit.
  .venv/bin/python -m src.skate --score 100       # No window. Every attempt waits a random time before the cue.
"""

import argparse
import collections
import time
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from .events import flight, score
from .g1 import build
from .ride import HZ, SUBSTEPS, trial
from .stairs import RISE

POLICY = "runs/m4/ollie_policy.npz"
CUE_MISS = .06  # Metres. How far off the best spot a cue for the stairs may put the pop.


class Skater:
    """The trained policy. It reads joint sensors, gyro, gravity direction and its own heading. It never reads the board."""

    def __init__(self, path=POLICY, noise=0.0, trick="ollie"):
        self.file = dict(np.load(path))
        self.tricks = [str(t) for t in self.file.get("tricks", ["ollie"])]  # Older files hold one ollie and no names.
        self.choose(trick)
        z = self.z
        self.model = m = build(stairs=any(int(x) for k, x in self.file.items() if k.endswith(".stairs")))
        joints = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
        self.qadr, self.vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.pelvis, self.board = m.body("g1_pelvis").id, m.body("board").id
        self.robot_q, self.robot_v = m.jnt_qposadr[m.body_jntadr[self.pelvis]], m.body_dofadr[self.pelvis]
        self.board_q, self.board_v = m.joint("deck").qposadr[0], m.joint("deck").dofadr[0]
        self.enc = [(z[f"w.enc.{i}.weight"], z[f"w.enc.{i}.bias"]) for i in range(0, 20, 2) if f"w.enc.{i}.weight" in z]
        self.dec = [(z[f"w.dec.{i}.weight"], z[f"w.dec.{i}.bias"]) for i in range(0, 20, 2) if f"w.dec.{i}.weight" in z]
        self.noise, self.rng = noise, np.random.default_rng(0)
        # Largest error of each sensor: joint angle, joint speed, gyro, gravity, own last command, heading.
        self.error = np.concatenate([np.full(n, x) for n, x in zip((29, 29, 3, 3, 29, 2), (.01, .5, .2, .05, 0, .03))])
        self.reset()

    def choose(self, trick):
        """Each trick has its own stance, instructions and recorded starts. The network is the same."""
        if trick not in self.tricks:
            raise ValueError(f"This policy knows {', '.join(self.tricks)}, not {trick}")
        self.trick = trick
        self.z = {k.removeprefix(f"{trick}."): x for k, x in self.file.items()}
        self.base, self.stairs = trick.split(" down ")[0], int(self.z.get("stairs", 0))

    def reset(self, start=None, cue=None):
        """`cue` is the time in seconds to begin the trick. None waits for `self.cued`."""
        self.frame, self.history, self.cued, self.cue = int(self.z["wait"]), None, False, cue
        self.before = self.z["act"][0]
        self.first = (self.z["start_q"], self.z["start_v"]) if start is None else (self.z["starts_q"][start], self.z["starts_v"][start])

    def back_up(self, seconds):
        """Start this many seconds of rolling earlier."""
        q, v = self.first[0].copy(), self.first[1]
        q[[self.board_q, self.robot_q]] -= v[self.board_v] * seconds
        self.first = q, v

    def due(self, d, miss=0.0):
        """Is this the moment to cue a trick down stairs? Whoever gives the cue watches the board roll toward the edge and calls it so that
        the pop lands near the right spot. The policy has the motion for that many stairs and receives the cue. It is never told where the edge is or how fast it rolls."""
        lead = (int(self.z["pop"]) - int(self.z["hold"])) / 50
        return d.qpos[self.board_q] + d.qvel[self.board_v] * lead >= float(self.z["pop_x"]) + miss

    def start(self, d, speed=0.0):
        mj.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.first
        d.ctrl[:] = np.clip(self.z["q0"] + self.z["alpha"] * self.before, self.z["lo"], self.z["hi"])

    @staticmethod
    def _run(layers, x):
        for i, (w, b) in enumerate(layers):
            x = w @ x + b
            if i < len(layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x

    def sensors(self, d):
        quat, R = d.qpos[self.robot_q + 3:self.robot_q + 7], np.empty(9)
        mj.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        facing = R[:2, 0] / np.linalg.norm(R[:2, 0])
        o = np.concatenate((d.qpos[self.qadr] - self.z["q0"], d.qvel[self.vadr], d.qvel[self.robot_v + 3:self.robot_v + 6], -R[2], self.before, facing))
        return o + self.noise * self.error * self.rng.uniform(-1, 1, len(o))

    def __call__(self, d):
        z, o = self.z, self.sensors(d)
        self.history = np.tile(o, (int(z["hist"]), 1)) if self.history is None else np.vstack((self.history[1:], o))
        if self.cue is not None and d.time >= self.cue:
            self.cued = True
        if self.cued and self.frame < z["hold"]:
            self.frame = int(z["hold"])
        norm = lambda x, n: np.clip((x - z[f"w.{n}.mean"]) / np.sqrt(z[f"w.{n}.var"] + 1e-4), -20, 20)
        code = np.tanh(self._run(self.enc, norm(z["goal"][self.frame], "goal_norm")))
        a = z["act"][self.frame] + self._run(self.dec, np.concatenate((code, norm(self.history, "obs_norm").ravel())))
        self.before = np.clip(a, -20, 20)
        if self.cued:
            self.frame = min(self.frame + 1, len(z["act"]) - 1)
        return np.clip(z["q0"] + z["alpha"] * self.before, z["lo"], z["hi"])


def one(job):
    path, i, disturbed, *trick = job
    s, rng = Skater(path, float(disturbed), *trick), np.random.default_rng(5000 + i)
    s.rng = np.random.default_rng(9000 + i)
    wait = rng.uniform(0, 4)
    s.reset(start=i, cue=None if s.stairs else wait)
    miss, cued = rng.uniform(-CUE_MISS, CUE_MISS) if s.stairs else 0., [wait]
    if s.stairs:
        s.back_up(wait - int(s.z["hold"]) / 50)  # A recorded start rolls for that long before its own cue.
    push = None
    if disturbed:
        m = s.model  # Physics it was not told about, and one shove while waiting or riding away.
        feet = [g for g in range(m.ngeom) if m.geom_priority[g] == 1]
        m.geom_friction[feet, 0] = rng.uniform(.7, 1.1)
        for name in ("front_pivot", "rear_pivot"):
            k = rng.uniform(.75, 1.35)
            m.jnt_stiffness[m.joint(name).id] *= k
            m.dof_damping[m.joint(name).dofadr[0]] *= k
        k = rng.uniform(.92, 1.08)
        m.actuator_gainprm[:, 0] *= k
        m.actuator_biasprm[:, 1] *= k
        away = rng.uniform(0, 2 * np.pi)
        pop = wait + (s.z["pop"] - s.z["hold"]) / 50
        push = (rng.choice([rng.uniform(0, max(wait, .1)), pop + rng.uniform(.6, 1.5)]), .1, rng.uniform(20, 40) * np.array([np.cos(away), np.sin(away), 0]))
    ride, speeds = 5., []

    def act(d):
        if .5 < d.time < wait:  # It should be standing still on the rolling board here, so any joint speed is shaking.
            speeds.append(d.qvel[s.vadr].copy())
        if s.stairs and not s.cued and s.due(d, miss):
            s.cued, cued[0] = True, d.time
        return s(d)
    t = trial(s, act, 0., wait + (s.z["land"] - s.z["hold"]) / 50 + ride + .5 * bool(s.stairs), push=push)  # The cue may come a little late.
    wait = cued[0]
    after = t[t.time_s > wait]
    fell = t.foot_ground | t.body_ground
    air = flight(after)
    result = "fell before the cue" if fell[t.time_s <= wait].any() else score(after, s.base, stairs=s.stairs)
    return result, bool(fell.any()), 0. if air is None else max(0., float(after.gap_m[slice(*air)].max(initial=0)) - s.stairs * RISE), 0. if air is None else (air[1] - air[0]) / HZ, float(wait), \
        float(np.sqrt(np.mean(np.square(speeds)))) if len(speeds) >= 25 else np.nan


def judge(path, n, disturbed, first, trick="ollie", workers=6):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(path, first + i, disturbed, trick) for i in range(n)]))
    base = trick.split(" down ")[0]
    wins = sum(r[0] == base for r in rows)
    both = sum(r[0] == base and not r[1] for r in rows)
    print(f"{'Disturbed' if disturbed else 'Normal'} starts: {wins} / {n} {base}s{trick.removeprefix(base)}{" stair" + "s" * (not trick.endswith("1")) if trick != base else ""} landed and ridden away. {both} / {n} were also still riding 5 s after landing.")
    print("  " + ", ".join(f"{c} {k}" for k, c in collections.Counter(r[0] for r in rows).most_common()))
    print(f"  median clearance {100 * np.median([r[2] for r in rows]):.1f} cm, median airtime {1000 * np.median([r[3] for r in rows]):.0f} ms, waits from 0 to 4 s before the cue")
    print(f"  median shake {np.nanmedian([r[5] for r in rows]):.2f} rad/s of joint speed while waiting for the cue")


def play(path):
    import mujoco.viewer
    s, state = Skater(path), {"slow": False, "reset": False, "push": 0, "armed": False}
    print(f"This policy knows: {', '.join(s.tricks)}. Set up for the {s.trick}.")

    def key(code):
        if code == 32:  # Down stairs the cue is held until the right moment.
            s.cued, state["armed"] = not s.stairs, True
        elif code == 84 and len(s.tricks) > 1:  # Each trick starts from its own stance, so this starts over.
            s.choose(s.tricks[(s.tricks.index(s.trick) + 1) % len(s.tricks)])
            print(f"Set up for the {s.trick}.")
            state["reset"] = True
        elif code in (82, 257):
            state["reset"] = True
        elif code == 83:
            state["slow"] = not state["slow"]
        elif code == 80:
            state["push"] = 5
    d, torso = mj.MjData(s.model), s.model.body("g1_torso_link").id
    s.start(d)
    with mujoco.viewer.launch_passive(s.model, d, key_callback=key) as view:
        view.cam.distance, view.cam.elevation, view.cam.azimuth = 2.8, -10, 100
        due = time.time()
        while view.is_running():
            if state["reset"]:
                s.reset()
                s.back_up(1.5 if s.stairs else 0)
                s.start(d)
                state["reset"] = state["armed"] = False
            if s.stairs and state["armed"] and s.due(d):
                s.cued = True
            d.ctrl[:] = s(d)
            d.xfrc_applied[torso, 1] = 40 if state["push"] else 0
            state["push"] = max(0, state["push"] - 1)
            mj.mj_step(s.model, d, nstep=SUBSTEPS)
            view.cam.lookat[:] = [d.qpos[0], d.qpos[1], .6]
            view.sync()
            due = max(due + .02 * (5 if state["slow"] else 1), time.time() - .1)  # Keep to the clock, but do not race to catch up.
            time.sleep(max(0, due - time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default=POLICY)
    parser.add_argument("--score", type=int, metavar="N", help="score N normal and N disturbed attempts instead of opening a window")
    parser.add_argument("--first", type=int, default=200, help="first recorded start to use")
    parser.add_argument("--trick", help="score only this one, such as 'tre flip'")
    a = parser.parse_args()
    if a.score:
        for trick in [a.trick] if a.trick else Skater(a.policy).tricks:
            judge(a.policy, a.score, False, a.first, trick)
            judge(a.policy, a.score, True, a.first + a.score, trick)
    else:
        play(a.policy)
