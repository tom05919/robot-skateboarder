"""Record attempts finely enough for slow motion, with every pose 400 times a second.

  PYTHONPATH=. python video/record.py scout POLICY.pt TRICK SEEDS     # What happens in each attempt, to pick from. TRICK counts from 0.
  PYTHONPATH=. python video/record.py save                            # Write everything in CLIPS to video/data. Needs torch and MuJoCo 4.2.
  PYTHONPATH=. python video/record.py crowd 784 8000 [WORKERS]        # That many different tre flips down three stairs, from start 8000 on.
  PYTHONPATH=. python video/record.py part 98 8000 [WORKERS]          # The same, for several jobs at once. Then `join` them.
  PYTHONPATH=. python video/record.py arrange                         # Place an already recorded crowd again, after changing SHOT.

Nothing is staged. Each clip is one attempt from its recorded start, run by a saved policy and judged by src.events."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from src.events import flight
from src.ride import HZ, SUBSTEPS
from src.stairs import LANE
from src.train import evaluate as E
from src.train.body import Body
from src.train.ref import stairs
from src.train.sim import NOMINAL, vary

OUT, EVERY = Path("video/data"), 4  # Physics steps per stored pose.
RANGE = 24.  # Metres or radians that 16 bits cover in the crowd.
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
    q = q[a0 // EVERY:a1 // EVERY].copy()
    q[:, [1, 14]] -= LANE * n
    edge = 0. if n else float(q[0, 0])
    q[:, [0, 13]] -= edge
    facts = dict(frames=len(q), width=q.shape[1], rate=HZ // EVERY, stairs=n, result=r["result"], won=bool(r["won"]), pop=pop - a0 / HZ,
                 land=float(t.time_s[min(air[1], len(t) - 1)]) - a0 / HZ if air is not None else None, fell=None if r["fell_at"] == np.inf else r["fell_at"] - a0 / HZ)
    (OUT / f"{name}.bin").write_bytes(q.astype(np.float32).tobytes())
    return name, facts


def crowd(seed):
    """One rider of the crowd: a whole attempt at 100 Hz in 16 bits, and whether it landed."""
    r, a, t = judged(FINAL, 7, seed)
    q = poses(FINAL, 7, seed, len(t) / HZ)[::4]
    q[:, [1, 14]] -= LANE * round(q[0, 1] / LANE)
    q[:, [8, 9, 11, 12]] = (q[:, [8, 9, 11, 12]] + np.pi) % (2 * np.pi) - np.pi  # Wheels turn many times.
    return np.round(q / RANGE * 32767).astype(np.int16), bool(r["won"]), float(t.time_s[flight(t)[0]]) if flight(t) is not None else 0.


# The crowd shot. Riders in a row cross the edge together, `gap` seconds behind the row in front, `apart` metres from each other.
SHOT = dict(shown=784, rows=10, gap=.42, apart=1.5, begin=4., pace=.55, seconds=4.4)


def arrange(q):
    """Who stands where, so that nobody rolls through anybody. They were simulated apart, and some fall in the path of those behind."""
    n, rows, step = SHOT["shown"], SHOT["rows"], SHOT["seconds"] / 24
    rng, who = np.random.default_rng(0), np.arange(SHOT["shown"]) % len(q)
    row, column = np.arange(n) % rows, np.arange(n) // rows
    when = SHOT["begin"] + SHOT["pace"] * step * np.arange(25) - SHOT["gap"] * row[:, None] + .04 * np.sin(column * 9.1 + row * 4)[:, None]
    frame = np.clip((when * 100).round().astype(int), 0, q.shape[1] - 1)
    spots = q[:, :, [[0, 1], [13, 14]]].astype(float) / 32767 * RANGE  # Board and body, seen from above.
    # Everyone who could ever meet: the same column or the next one, up to three rows apart.
    a, b = np.array([(i, j) for i in range(n) for j in range(i + 1, min(n, i + 2 * rows)) if column[j] - column[i] <= 1 and abs(row[j] - row[i]) <= 3]).T

    def close(pairs, who):
        i, j = a[pairs], b[pairs]
        at = lambda s: spots[who[s][:, None], frame[s]] + np.stack((np.zeros(len(s)), column[s] * SHOT["apart"]), -1)[:, None, None]
        x, y = at(i), at(j)
        return np.linalg.norm(x[:, :, :, None] - y[:, :, None], axis=-1).min((1, 2, 3)) < .82  # A board is 0.81 m long.
    everyone = np.arange(len(a))
    bad = close(everyone, who)
    first = int(bad.sum())
    touching = [np.flatnonzero((a == i) | (b == i)) for i in range(n)]
    for _ in range(40000):
        if not bad.any():
            break
        p = rng.choice(np.flatnonzero(bad))
        i, j = rng.choice([a[p], b[p]]), rng.integers(n)
        new, near = who.copy(), np.union1d(touching[i], touching[j])
        new[[i, j]] = who[[j, i]]
        now = close(near, new)
        if now.sum() <= bad[near].sum():
            who, bad[near] = new, now
    print(f"pairs that would touch: {first} at first, {int(bad.sum())} after swapping riders")
    return who.tolist()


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
    workers = int(sys.argv[4]) if sys.argv[1] in ("crowd", "part") and len(sys.argv) > 4 else 5
    with ProcessPoolExecutor(workers) as pool:
        if sys.argv[1] == "scout":
            path, trick, seeds = sys.argv[2], int(sys.argv[3]), sys.argv[4]
            a, b = map(int, seeds.split("-"))
            print("\n".join(pool.map(scout, [(path, trick, s) for s in range(a, b)])))
        elif sys.argv[1] == "arrange":
            facts = json.loads((OUT / "crowd.json").read_text())
            q = np.fromfile(OUT / "crowd.bin", np.int16).reshape(facts["count"], facts["frames"], facts["width"])
            (OUT / "crowd.json").write_text(json.dumps(facts | SHOT | {"who": arrange(q)}))
        elif sys.argv[1] == "part":
            n, first = int(sys.argv[2]), int(sys.argv[3])
            q, won, pop = zip(*pool.map(crowd, range(first, first + n)))
            np.savez(OUT / f"part_{first}.npz", q=np.stack(q), won=won, pop=pop)
            print(f"{sum(won)} of {n} landed")
        elif sys.argv[1] in ("crowd", "join"):
            if sys.argv[1] == "join":
                parts = [np.load(p) for p in sorted(OUT.glob("part_*.npz"))]
                rows = [(q, bool(w), float(p)) for x in parts for q, w, p in zip(x["q"], x["won"], x["pop"])]
                n = len(rows)
            else:
                n, first = int(sys.argv[2]), int(sys.argv[3])
                rows = list(pool.map(crowd, range(first, first + n)))
            assert max(abs(q).max() for q, _, _ in rows) < 32767
            (OUT / "crowd.bin").write_bytes(np.stack([q for q, _, _ in rows]).tobytes())
            facts = dict(SHOT, who=arrange(np.stack([q for q, _, _ in rows])), count=n, frames=len(rows[0][0]), width=rows[0][0].shape[1], rate=100, range=RANGE, landed=sum(w for _, w, _ in rows), pops=[round(p, 3) for _, _, p in rows])
            (OUT / "crowd.json").write_text(json.dumps(facts))
            print(f"{facts['landed']} of {n} landed, pops at {min(facts['pops']):.2f} to {max(facts['pops']):.2f} s, {(OUT / 'crowd.bin').stat().st_size / 1e6:.0f} MB")
        else:
            facts = dict(pool.map(one, CLIPS.items()))
            facts["imagined"] = imagined(FINAL, "runs/m6/down_k/last.pt", *CLIPS["ender"][1:3], facts["ender"])
            (OUT / "clips.json").write_text(json.dumps(facts))
            for k, f in facts.items():
                k != "imagined" and print(f"{k:12} {f['result']:28} {f['frames'] / f['rate']:.1f} s, pop {f['pop']:.2f}")
