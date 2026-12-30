"""Record the attempts the site shows. All of them are real simulated attempts from saved policies, except the two target motions.

  PYTHONPATH=. python site/tools/attempts.py LAST.pt     # In the scoring environment. LAST.pt holds the learned model."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
import src.train.evaluate as E  # noqa: E402
from src.events import debounce, flight, intervals, score  # noqa: E402
from src.train.body import Body, State  # noqa: E402
from src.train.nets import World  # noqa: E402
from src.train.ref import load  # noqa: E402
from src.train.sim import NOMINAL, RANGES  # noqa: E402
from src.train.task import Task  # noqa: E402

OUT, SEED, FINAL = Path("site/public/data"), 7003, "runs/m5/stand_steady/policy_029589.pt"
RANGE = 12.  # Every pose number fits in 16 bits over this range, metres or radians.
data, index = bytearray(), {}


def put(name, q, **facts):
    q = np.asarray(q, float).copy()
    q[:, [0, 13]] -= q[0, 0]  # Start at the origin.
    q[:, [1, 14]] -= q[0, 1]
    q[:, [8, 9, 11, 12]] = (q[:, [8, 9, 11, 12]] + np.pi) % (2 * np.pi) - np.pi  # Wheels turn many times.
    assert abs(q).max() < RANGE, name
    x = np.round(q / RANGE * 32767).astype(np.int16)
    index[name] = {"at": len(data), "frames": len(x), "width": x.shape[1], **facts}
    data.extend(x.tobytes() + b"\0" * (-x.nbytes % 4))


def attempt(path, trick, seed=SEED, control=None):
    """One attempt from a recorded start, with every physics step of its trace."""
    kept, real = {}, E.trial
    maker = E.Controller
    if control:
        E.Controller = control

    def spy(*a, **k):
        kept["trace"] = real(*a, **k)
        return kept["trace"]
    E.trial = spy
    r, a = E.attempt(path, seed, trick=trick)
    E.trial, E.Controller = real, maker
    return r, a, kept["trace"]


class Unaided(E.Controller):
    """Only the motor commands of the planned motion, with nothing correcting them."""

    def __call__(self, d):
        a, b = self.ref.act[self.f], self.body
        self.f = min(self.f + 1, self.ref.T - 1)
        target = torch.maximum(torch.minimum(b.q0 + b.alpha * a, b.hi), b.lo).numpy().astype(float)
        self.log.append((d.qpos.copy(), d.qvel.copy(), target))
        return target


def show(name, path, trick, **k):
    r, a, t = attempt(path, trick, **k)
    air = flight(t)
    up = float(t.time_s[air[0]]) if air is not None else None
    down = float(t.time_s[air[1]]) if air is not None and air[1] < len(t) else None
    put(name, a["qpos"], result=r["result"], won=bool(r["won"]), pop=up, land=down, fell=r["fell_at"] if np.isfinite(r["fell_at"]) else None)
    print(f"{name:14} {r['result']:28} pop {up} land {down} fell {r['fell_at']}")
    return r, a, t


def judge_story():
    """An ollie that the first scorer failed because one foot left the deck for a few milliseconds at the moment it looked."""
    for seed in range(33000, 33040):
        r, a, t = attempt("runs/m5/steady/policy_015831.pt", 0, seed)
        air = flight(t)
        b = air[1]
        at = b + 160
        feet = [np.asarray(f, bool) for f in (t.front_foot, t.rear_foot)]
        if r["won"] and any(not f[at] and f[at - 20:at + 20].mean() > .5 for f in feet):
            ms = lambda flag: [[round((x - b) / 1.6, 2), round((y - b) / 1.6, 2)] for x, y in intervals(~flag[:b + 640]) if y > b - 160]
            put("judge", a["qpos"], result=r["result"], won=True, pop=float(t.time_s[air[0]]), land=float(t.time_s[b]), fell=None, off={"front": ms(feet[0]), "rear": ms(feet[1])})
            print("judge", seed, index["judge"]["off"])
            return


def imagined(last):
    """What the learned model expects from the pop onward, given only one real state and the motor commands."""
    b = Body()
    r, a, t = attempt(FINAL, 1)
    ref = load("runs/m3/ref/cue.npz,runs/m5/ref/tre_stand.npz", b)
    task = Task(b, ref)
    wm = World(task.feature_dim, len(RANGES), (1024, 1024, 1024))
    wm.load_state_dict(torch.load(last, map_location="cpu", weights_only=False)["parts"]["wm"])
    f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    act = (f32(a["target"]) - b.q0) / b.alpha
    s0 = b.read(f32(a["qpos"]), f32(a["qvel"]))
    xi = NOMINAL.copy()
    xi[-1] = 0
    xi, start, steps = task.context(f32(xi))[None], int(flight(t)[0] / 32) - 4, 32
    s, rows = State(*(x[start][None] for x in s0)), [a["qpos"][start]]
    with torch.no_grad():
        for i in range(start, start + steps):
            s, _ = wm(s, task.features(s), act[i][None], act[i - 1][None], xi)
            q = b.arrays(s)[0][0].numpy().astype(float)
            q[[8, 9, 11, 12]] = 0
            rows.append(q)
    rows = np.array(rows)
    true = a["qpos"][start:start + steps + 1]
    gap = np.linalg.norm(rows[:, :3] - true[:, :3], axis=1)
    both = np.concatenate((true[:1], rows[1:]))
    put("imagined", both, start=start, offset=[float(x) for x in true[0, :2] - a["qpos"][0, :2]])
    print(f"imagined {steps} steps from {start}: board off by {gap[8] * 1000:.0f}, {gap[16] * 1000:.0f} and {gap[-1] * 1000:.0f} mm after 0.16, 0.32 and 0.64 s")


def main():
    show("tre", FINAL, 1)
    show("ollie", FINAL, 0)
    show("unaided", FINAL, 1, control=Unaided)
    for i in (586, 983, 1392, 2492, 4154, 8695):
        show(f"at{i}", f"runs/m5/tre_scratch/policy_{i:06d}.pt", 0)
    show("lean", "runs/m5/both_skips/policy_016482.pt", 1)
    judge_story()
    imagined(sys.argv[1])
    OUT.joinpath("attempts.bin").write_bytes(data)
    OUT.joinpath("attempts.json").write_text(json.dumps({"range": RANGE, "clips": index}))
    print(f"{len(data) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
