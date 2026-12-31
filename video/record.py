"""Record attempts finely enough for slow motion: every pose 400 times a second, plus when things touched, for the sound.

  PYTHONPATH=. python video/record.py scout POLICY.pt TRICK SEEDS     # What happens in each attempt, to pick from. TRICK counts from 0.
  PYTHONPATH=. python video/record.py save                            # Write everything in CLIPS to video/data. Needs torch and MuJoCo 4.2.

Nothing is staged. Each clip is one attempt from its recorded start, run by a saved policy and judged by src.events."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from src.events import debounce, flight, intervals, score
from src.ride import HZ, SUBSTEPS
from src.stairs import LANE
from src.train import evaluate as E
from src.train.body import Body
from src.train.ref import stairs
from src.train.sim import NOMINAL, vary

OUT, EVERY = Path("video/data"), 4  # Physics steps per stored pose.
FINAL, SCRATCH = "runs/m6/final/policy.pt", "runs/m5/tre_scratch/policy_{:06d}.pt"

# name: (policy, trick, seed, seconds before the pop or the end, seconds after)
CLIPS = {
    "ender": (FINAL, 7, 7000, 1.6, 3.2),       # Tre flip down three, the one on the website's cover.
    "one": (FINAL, 5, 7000, 1.4, 1.8),         # Tre flip down one.
    "two": (FINAL, 3, 7001, 1.4, 1.8),         # Ollie down two.
    "three": (FINAL, 4, 7002, 1.4, 1.8),       # Ollie down three.
    "flat": (FINAL, 1, 7003, 1.6, 2.0),
    "first": (SCRATCH.format(8695), 0, 7003, 1.2, 1.8),  # An early landing, on flat ground.
    "slam1": (SCRATCH.format(983), 0, 7003, 1.0, 1.6),
    "slam2": (SCRATCH.format(1392), 0, 7001, 1.0, 1.6),
    "slam3": (SCRATCH.format(2492), 0, 7004, 1.0, 1.6),
    "slam4": (SCRATCH.format(4154), 0, 7003, 1.0, 2.2),
    "slam5": ("runs/m6/big_a/policy_000001.pt", 7, 7000, 1.2, 2.0),  # The flatground policy meets three stairs for the first time.
    "slam6": ("runs/m6/big_a/policy_000001.pt", 7, 7008, 1.2, 2.0),
    "slam7": ("runs/m6/big_a/policy_000001.pt", 4, 7002, 1.2, 2.0),
    "slam8": ("runs/m6/big_c/policy_000459.pt", 7, 7000, 1.2, 2.0),
}


def poses(path, trick, seed, seconds):
    """The same loop as src.ride.trial, keeping the poses in between."""
    torch.set_num_threads(1)
    file = torch.load(path, map_location="cpu", weights_only=False)
    body = Body(stairs=stairs(file["ref"]))
    control = E.Controller(file, body, trick)
    q, v, _ = control.ref.start(0, np.random.default_rng(seed), 1.)
    physics = NOMINAL.copy()
    physics[-1] = 0
    m = vary(body.m, physics)
    d, rider = mj.MjData(m), E.Start(body, m, q, v)
    rider.start(d, 0.)
    out = []
    for step in range(int(seconds * HZ)):
        if step % EVERY == 0:
            out.append(d.qpos.copy())
        if step % SUBSTEPS == 0:
            d.ctrl[:] = control(d)
        mj.mj_step(m, d)
    return np.array(out)


def judged(path, trick, seed):
    r, a = E.attempt(path, seed, trick=trick, full=True)
    return r, a, a["trace"].view(np.recarray)


def scout(job):
    path, trick, seed = job
    r, a, t = judged(path, trick, seed)
    air = flight(t)
    air = (0, 0) if air is None else air
    first = None if r["fell_at"] == np.inf else r["fell_at"]
    fast = max(np.linalg.norm(np.diff(a["qpos"][:, 13:16], axis=0), axis=1)) * 50
    turned = np.degrees(t.flip_rad.max() - t.flip_rad.min())
    return f"seed {seed}: {r['result']:28} pop {t.time_s[air[0]]:.2f} land {t.time_s[min(air[1], len(t) - 1)]:.2f} fell {first} fastest body {fast:.1f} m/s, board rolled {turned:.0f} deg"


def one(item):
    name, (path, trick, seed, before, after) = item
    r, a, t = judged(path, trick, seed)
    q = poses(path, trick, seed, len(t) / HZ)
    assert np.allclose(q[::SUBSTEPS // EVERY][:len(a["qpos"])], a["qpos"], atol=1e-9), name  # Exactly the attempt that was judged.
    air, n = flight(t), int(round(q[0, 1] / LANE))
    pop = before if air is None else float(t.time_s[air[0]])
    a0, a1 = max(0, int((pop - before) * HZ)), min(len(t), int((pop + after) * HZ))
    q, cut = q[a0 // EVERY:a1 // EVERY].copy(), t[a0:a1]
    q[:, [1, 14]] -= LANE * n
    edge = 0. if n else float(q[0, 0])
    q[:, [0, 13]] -= edge
    at = lambda flag, blip=.004: [round(float(cut.time_s[i] - cut.time_s[0]), 4) for i, _ in intervals(debounce(flag, cut.time_s, gap=.03, blip=blip)) if i > 0]
    facts = dict(frames=len(q), width=q.shape[1], rate=HZ // EVERY, stairs=n, result=r["result"], won=bool(r["won"]), pop=pop - a0 / HZ,
                 land=float(t.time_s[min(air[1], len(t) - 1)]) - a0 / HZ if air is not None else None, fell=None if r["fell_at"] == np.inf else r["fell_at"] - a0 / HZ,
                 tail=at(cut.tail_ground, 0), wheels=at(cut.wheels), deck=at(cut.deck_ground), body=at(cut.body_ground | cut.foot_ground), front=at(cut.front_foot), rear=at(cut.rear_foot),
                 speed=[round(float(x), 2) for x in cut.vx_m_s[::32]], rolling=[int(x) for x in cut.wheels[::32]])
    (OUT / f"{name}.bin").write_bytes(q.astype(np.float32).tobytes())
    return name, facts


def imagined(policy, last, trick, seed, clip):
    """The world model's version of a clip's flight, given one real state just before the pop and the motor commands."""
    from src.train.body import State
    from src.train.nets import World
    from src.train.ref import load
    from src.train.sim import RANGES
    from src.train.task import Task
    file = torch.load(last, map_location="cpu", weights_only=False)
    b = Body(stairs=True)
    r, a, t = judged(policy, trick, seed)
    task = Task(b, load(file["ref"], b))
    wm = World(task.feature_dim, len(RANGES), (1024, 1024, 1024))
    wm.load_state_dict(file["parts"]["wm"])
    f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    act, s0, xi = (f32(a["target"]) - b.q0) / b.alpha, b.read(f32(a["qpos"]), f32(a["qvel"])), NOMINAL.copy()
    xi[-1] = 0
    xi, pop = task.context(f32(xi))[None], float(t.time_s[flight(t)[0]])
    start, n = int(pop * 50) - 4, 32
    s, rows = State(*(x[start][None] for x in s0)), [a["qpos"][start].copy()]
    with torch.no_grad():
        for i in range(start, start + n):
            s, _ = wm(s, task.features(s), act[i][None], act[i - 1][None], xi)
            rows.append(b.arrays(s)[0][0].numpy().astype(float))
    q = np.array(rows)
    gap = np.linalg.norm(q[:, :3] - a["qpos"][start:start + n + 1, :3], axis=1)
    q[:, [1, 14]] -= LANE * round(q[0, 1] / LANE)
    q[:, [8, 9, 11, 12]] = 0
    (OUT / "imagined.bin").write_bytes(q.astype(np.float32).tobytes())
    print(f"imagined: board off by {gap[8] * 1000:.0f}, {gap[16] * 1000:.0f} and {gap[-1] * 1000:.0f} mm after 0.16, 0.32 and 0.64 s")
    return dict(frames=len(q), width=q.shape[1], rate=50, pop=pop - start / 50, start=clip["pop"] - (pop - start / 50))


if __name__ == "__main__":
    with ProcessPoolExecutor(3 if sys.argv[1] == 'scout' else 5) as pool:
        if sys.argv[1] == "scout":
            path, trick, seeds = sys.argv[2], int(sys.argv[3]), sys.argv[4]
            a, b = map(int, seeds.split("-"))
            print("\n".join(pool.map(scout, [(path, trick, s) for s in range(a, b)])))
        else:
            facts = dict(pool.map(one, CLIPS.items()))
            facts["imagined"] = imagined(FINAL, "runs/m6/down_k/last.pt", *CLIPS["ender"][1:3], facts["ender"])
            (OUT / "clips.json").write_text(json.dumps(facts))
            for k, f in facts.items():
                k != "imagined" and print(f"{k:12} {f['result']:28} {f['frames'] / f['rate']:.1f} s, pop {f['pop']:.2f}, tail {f['tail'][:3]}, body down {f['body'][:2]}")
