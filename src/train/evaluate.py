"""Judge a trained policy in ordinary MuJoCo with the independent scorer. Every attempt starts at the first reference
frame with a small recorded change, runs once with no resets, and counts.

  python -m src.train.evaluate runs/m4/wm0/policy.pt --attempts 20 --out runs/m4/wm0/eval.npz
"""

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
import torch

from ..events import flight, score
from ..ride import HZ, trial
from ..stairs import RISE
from .body import DT, Body
from .nets import HIST, Policy, grow
from .ref import Ref, stairs
from .rot import mv, quat_mat
from .sim import NOMINAL, sample_variants, vary
from .task import OBS, SENSOR_NOISE, SENSOR_SIZES, sense


class Controller:
    """The deployed policy. It reads the robot's joints and pelvis sensors from the simulator and nothing else."""

    def __init__(self, file, body, trick=0):
        many = file["ref"] if isinstance(file["ref"], list) else [file["ref"]]
        self.body, self.ref = body, Ref(many[trick], body)
        self.pi = Policy(OBS, self.ref.goal.shape[-1], tuple(file["hidden"]))
        self.pi.load_state_dict(grow(file["policy"], OBS))
        self.noise = torch.cat([torch.full((n,), x) for n, x in zip(SENSOR_SIZES, SENSOR_NOISE)])
        self.reset()

    def reset(self, seed=None):
        self.f, self.history, self.before = 0, None, self.ref.act[0]
        self.rng = None if seed is None else torch.Generator().manual_seed(seed)  # A seed switches sensor noise on.
        self.log = []

    def observe(self, d):
        b, f32 = self.body, lambda x: torch.tensor(np.array(x), dtype=torch.float32)
        q, v = f32(d.qpos[b.qadr]), f32(d.qvel[b.vadr])
        R, gyro = quat_mat(f32(d.qpos[b.rq + 3:b.rq + 7])), f32(d.qvel[b.rv + 3:b.rv + 6])
        o = sense(R, mv(R, gyro), q, v, self.before, b.q0)
        return o if self.rng is None else o + (2 * torch.rand(OBS, generator=self.rng) - 1) * self.noise

    @torch.no_grad()
    def __call__(self, d):
        o, b, r = self.observe(d), self.body, self.ref
        self.history = o.repeat(HIST, 1) if self.history is None else torch.cat((self.history[1:], o[None]))
        a = self.pi(self.history[None], r.goal[self.f][None], r.act[self.f][None])[0].clamp(-20, 20)
        self.before, self.f = a, min(self.f + 1, r.T - 1)
        target = torch.maximum(torch.minimum(b.q0 + b.alpha * a, b.hi), b.lo).numpy().astype(float)
        self.log.append((d.qpos.copy(), d.qvel.copy(), target))
        return target


class Start:
    """What src.ride.trial needs to know about the robot, plus one starting state."""

    def __init__(self, body, model, q, v):
        self.model, self.qpos0, self.qvel0, self.qadr, self.board_v = model, q, v, body.qadr, body.bv
        self.board, self.pelvis = model.body("board").id, model.body("g1_pelvis").id

    def start(self, d, speed):
        mj.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.qpos0, self.qvel0


def attempt(path, seed, scale=1., noisy=False, varied=False, seconds=None, trick=0, full=False):
    """One full attempt. Returns its result as plain numbers and the replay arrays. `full` keeps every physics step of the trace."""
    torch.set_num_threads(1)
    file = torch.load(path, map_location="cpu", weights_only=False)
    body = Body(stairs=stairs(file["ref"]))
    control = Controller(file, body, trick)
    r, rng = control.ref, np.random.default_rng(seed)
    q, v, change = r.start(0, rng, scale)
    physics = sample_variants(2, 10_000 + seed)[1] if varied else NOMINAL.copy()
    physics[-1] = 0  # The scorer's own loop applies motor commands at once.
    control.reset(seed if noisy else None)
    t = trial(Start(body, vary(body.m, physics), q, v), control, 0., seconds or r.T * DT)
    air = flight(t)
    off = slice(*air) if air is not None else slice(0, 0)
    fell = t.foot_ground | t.body_ground
    out = {"seed": seed, "result": score(t, r.trick, stairs=r.stairs), "won": score(t, r.trick, stairs=r.stairs) == r.trick, "airtime": (off.stop - off.start) / HZ, "clearance": max(0., float(t.gap_m[off].max(initial=0)) - r.stairs * RISE),
           "strike": bool(t.tail_ground[:off.start or None].any()), "fell_at": float(t.time_s[fell.argmax()]) if fell.any() else np.inf,
           "tail_pitch": float(np.degrees(t.pitch_rad.max())), "end_speed": float(t.vx_m_s[-1]), "torque": float(t.torque_share.max()),
           **{k: np.round(x, 4).tolist() if np.ndim(x) else round(float(x), 4) for k, x in change.items()}, "physics": np.round(physics, 3).tolist()}
    qpos, qvel, target = (np.array(x) for x in zip(*control.log))
    return out, {"qpos": qpos, "qvel": qvel, "target": target, "trace": np.array(t if full else t[::4])}


def evaluate(path, attempts=20, seed=1000, workers=4, **kw):
    if workers <= 1:
        return [attempt(path, seed + i, **kw) for i in range(attempts)]
    with ProcessPoolExecutor(workers) as pool:
        return [f.result() for f in [pool.submit(attempt, path, seed + i, **kw) for i in range(attempts)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--start-noise", type=float, default=1., help="scale of the changes to stance, speed and joints")
    parser.add_argument("--sensor-noise", action="store_true")
    parser.add_argument("--varied", action="store_true", help="also change friction, truck stiffness, board mass and motor gains")
    parser.add_argument("--trick", type=int, default=0, help="which clip, if the policy knows several")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", help="save results and replays to this npz")
    args = parser.parse_args()
    runs = evaluate(args.policy, args.attempts, args.seed, args.workers, scale=args.start_noise, noisy=args.sensor_noise, varied=args.varied, trick=args.trick)
    print(f"{'seed':>5} {'result':32} {'air ms':>6} {'clear cm':>8} {'strike':>6} {'fell s':>6} {'pitch':>5} {'m/s':>5} {'torque':>6}   start changes")
    for r, _ in runs:
        print(f"{r['seed']:5} {r['result']:32} {r['airtime'] * 1000:6.0f} {r['clearance'] * 100:8.1f} {'yes' if r['strike'] else 'no':>6} "
              f"{r['fell_at']:6.2f} {r['tail_pitch']:5.0f} {r['end_speed']:5.2f} {r['torque']:6.0%}   speed {r['speed']:+.2f} m/s, stance "
              f"{r['stance_x'] * 1000:+.0f}/{r['stance_y'] * 1000:+.0f} mm {np.degrees(r['stance_yaw']):+.1f} deg, joints {np.degrees(r['joint_rms']):.1f} deg rms")
    wins = sum(r["won"] for r, _ in runs)
    print(f"\nLanded and ridden away: {wins} / {len(runs)}")
    for reason, n in collections.Counter(r["result"] for r, _ in runs).most_common():
        print(f"  {n:3} {reason}")
    print(f"Tail strikes {sum(r['strike'] for r, _ in runs)}, median airtime {np.median([r['airtime'] for r, _ in runs]) * 1000:.0f} ms, "
          f"best board clearance {max(r['clearance'] for r, _ in runs) * 100:.1f} cm")
    if args.out:
        data = {f"{k}_{i}": x for i, (_, a) in enumerate(runs) for k, x in a.items()}
        np.savez_compressed(args.out, results=np.array([repr(r) for r, _ in runs]), **data)
        print(f"Saved {args.out}. For attempt i, qpos_i holds poses at 50 Hz and trace_i the physics record at {HZ // 4} Hz.")


if __name__ == "__main__":
    main()
