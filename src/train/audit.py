"""Do the training reward and the scorer agree? Run this after changing either one, or the motion being copied.

  python -m src.train.audit runs/m5/both_skips/policy_016482.pt runs/m5/steady/policy_014176.pt

It films nothing and trains nothing. Attempts run in ordinary MuJoCo, then the same recordings go through the training reward.
A flaw that training does not pay less for is a blind spot: the policy has no reason to stop doing it. Give it several policies,
good and bad, because a flaw that never happens cannot be tested.
"""

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from ..events import MIN_ROLL_M_S, flight
from ..ride import HZ, SUBSTEPS
from .body import FRONT, REAR, Body
from .evaluate import attempt
from .ref import load, stairs
from .task import STEP, Task

COLUMNS = ("front_foot", "rear_foot", "foot_ground", "body_ground", "tail_ground", "wheels", "deck_ground")  # In the order of FLAGS.


def pay(task, first, frames, a):
    """Training reward for each control step of a recorded attempt, as a share of the best, and whether training calls it lost."""
    b, ref, t, n = task.body, task.ref, a["trace"], len(a["qpos"]) - 1
    f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    seen = np.stack([t[c][:n * SUBSTEPS].reshape(n, SUBSTEPS) for c in COLUMNS], -1)
    touch = f32(seen.any(1))
    touch[:, [FRONT, REAR]] = f32(seen[..., [FRONT, REAR]].mean(1))
    s, f = b.read(f32(a["qpos"][1:]), f32(a["qvel"][1:])), first + torch.arange(1, n + 1).clamp(max=frames - 1)
    act = (f32(a["target"]) - b.q0) / b.alpha
    before = torch.cat((ref.act[first][None], act[:n - 1]))
    return (task.reward(s, touch, f, act[:n], before) / STEP).numpy(), task.over(s, touch, f).numpy()


def flaws(r, t):
    """What physically went wrong after touchdown, measured at every physics step."""
    air = flight(t)
    if air is None or air[1] + 2 * HZ > len(t):
        return None
    ms = lambda k: air[1] + int(k * HZ / 1000)
    early, ride = slice(ms(40), ms(400)), slice(ms(20), ms(1100))
    return {"fell": np.isfinite(r["fell_at"]), "off_ms": 1000 / HZ * float((~t.front_foot[early]).sum() + (~t.rear_foot[early]).sum()),
            "jolted": bool((t.vx_m_s[ride] < MIN_ROLL_M_S).any()), "stairs": bool(t.stairs[air[0]:].any())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=33000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    raw = torch.load(args.policies[0], map_location="cpu", weights_only=False)["ref"]
    raw = raw if isinstance(raw, list) else [raw]
    ref = load(raw, Body(stairs=stairs(raw)))
    task, parts = Task(ref.body, ref), getattr(ref, "parts", [ref])
    with ProcessPoolExecutor(args.workers) as pool:
        for k, part in enumerate(parts):
            first, rows, cheap, steps = int(ref.firsts[k]), [], 0, 0
            for path in args.policies:
                jobs = [pool.submit(attempt, path, args.seed + i, trick=k, full=True) for i in range(args.attempts)]
                results = []
                for r, a in (j.result() for j in jobs):
                    a["trace"] = a["trace"].view(np.recarray)
                    reward, lost = pay(task, first, part.T, a)
                    end = int(lost.argmax()) if lost.any() else len(reward)
                    cheap, steps = cheap + int((reward[:end] < 0).sum()), steps + end
                    results.append(r["result"])
                    flaw = flaws(r, a["trace"])
                    if flaw:
                        rows.append(flaw | {"pay": reward[part.land - 1:part.land + 25].mean(), "way_down": reward[part.pop:part.land + 5].mean(), "result": r["result"]})
                print(f"{part.name}, {path}: {dict(collections.Counter(results).most_common())}")
            up = [x for x in rows if not x["fell"]]
            if not up:
                continue
            calm, rough = np.quantile([x["off_ms"] for x in up], [.33, .67])
            clean = [x for x in up if x["off_ms"] <= calm and not x["jolted"] and not x["stairs"]]
            good = [x["pay"] for x in clean]
            print(f"  clean landings: {len(good)}, with feet off for at most {calm:.0f} ms between 40 and 400 ms after touchdown. How often they are paid more than")
            for name, group in (("falls", [x for x in rows if x["fell"]]), (f"feet off for over {rough:.0f} ms", [x for x in up if x["off_ms"] > rough]),
                                ("board jolted to a stop", [x for x in up if x["jolted"]])):
                if len(group) < 5 or len(good) < 5:
                    print(f"    {name:26} too few to tell ({len(group)})")
                    continue
                share = np.mean(np.array(good)[:, None] > np.array([x["pay"] for x in group])[None])
                print(f"    {name:26} {share:4.0%} of the time ({len(group)}){'   <-- BLIND SPOT' if share < .6 else ''}")
            hits = [x["way_down"] for x in rows if x["stairs"]]
            if part.stairs and len(hits) >= 5 and len(clean) >= 5:  # Judged from the pop until just after landing, because that is when it happens.
                share = np.mean(np.array([x["way_down"] for x in clean])[:, None] > np.array(hits)[None])
                print(f"    {'touched a step':26} {share:4.0%} of the time ({len(hits)}){'   <-- BLIND SPOT' if share < .6 else ''}")
            print(f"  steps that pay less than ending the attempt: {cheap} of {steps}")


if __name__ == "__main__":
    main()
