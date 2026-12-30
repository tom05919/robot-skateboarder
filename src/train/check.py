"""Can the learned dynamics be trusted? Compare their predictions with the simulator on attempts they never trained on.

From the same state and actions, predict 1, 4 and 8 control steps ahead with no correction in between.

  python -m src.train.check runs/m4/wm0/last.pt --out runs/m4/wm0/check.npz
"""

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from .body import DECK, FLAGS, FRONT, REAR, TAIL, WHEEL, Body, State
from .env import Env
from .nets import OUT, Policy, World
from .ref import Ref, stairs
from .rot import heading, mm
from .task import OBS, Task

STEPS, SHOW = 8, (1, 4, 8)
PHASES = ("riding", "pop", "air", "landing")
MEASURES = ("height mm", "pitch deg", "spin deg", "feet mm")


def load(path, device, native, worlds, seed, threads):
    file = torch.load(path, map_location=device, weights_only=False)
    if file["algo"] != "wm":
        raise ValueError("This checkpoint has no learned dynamics")
    args, body = SimpleNamespace(**file["args"]), Body(device, stairs=stairs(file["ref"]))
    task = Task(body, Ref(file["ref"], body))
    env = Env(task, worlds, native, seed, probes=0, threads=threads)
    pi, wm = Policy(OBS, task.goal_dim, args.pi_hidden).to(device), World(task.feature_dim, env.xi.shape[-1], args.wm_hidden).to(device)
    pi.load_state_dict(file["parts"]["ema"]), wm.load_state_dict(file["parts"]["wm"])
    return task, env, pi.eval(), wm.eval()


def pick(s, *i):
    return s.map(lambda x: x[i])


@torch.no_grad()
def record(env, pi, steps, noise):
    """Fresh attempts from new random starts. None of this data has ever been in a replay buffer."""
    rows = []
    for _ in range(steps):
        a = pi(env.history, env.ref.goal[env.f], env.ref.act[env.f])
        rows.append(env.step(a + noise * torch.randn_like(a)))
    stack = lambda k: torch.stack([r[k] for r in rows])
    out = {k: stack(k) for k in ("a", "before", "f", "touch", "done", "ok")}
    out["s"], out["n"] = (State(*(torch.stack(x) for x in zip(*(r[k] for r in rows)))) for k in ("s", "n"))
    return out


@torch.no_grad()
def predict(task, wm, s, acts, before, xi):
    """Open-loop prediction. acts is (B, STEPS, 29)."""
    states, touch = [], []
    for k in range(acts.shape[1]):
        s, logits = wm(s, task.features(s), acts[:, k], before, xi)
        before = acts[:, k]
        states.append(s), touch.append(torch.sigmoid(logits))
    return State(*(torch.stack(x, 1) for x in zip(*states))), torch.stack(touch, 1)


@torch.no_grad()
def coast(wm, s, steps):
    """The guess that needs no learning: every velocity stays as it is."""
    out = []
    for _ in range(steps):
        s = wm.integrate(s, torch.zeros(len(s.p), OUT, device=s.p.device))
        out.append(s)
    return State(*(torch.stack(x, 1) for x in zip(*out)))


def measure(body, s):
    pitch = torch.asin(s.bR[..., 2, 0].clamp(-1, 1))
    return {"height mm": s.bp[..., 2:] * 1000, "pitch deg": torch.rad2deg(pitch)[..., None], "feet mm": body.feet(s)[0].flatten(-2) * 1000,
            "spin": heading(s.bR)}


def gaps(body, guess, truth):
    a, b = measure(body, guess), measure(body, truth)
    turn = mm(a["spin"].transpose(-1, -2), b["spin"])
    out = {"height mm": (a["height mm"] - b["height mm"]).abs()[..., 0], "pitch deg": (a["pitch deg"] - b["pitch deg"]).abs()[..., 0],
           "spin deg": torch.rad2deg(torch.atan2(turn[..., 1, 0], turn[..., 0, 0]).abs()),
           "feet mm": (a["feet mm"] - b["feet mm"]).unflatten(-1, (2, 3)).norm(dim=-1).mean(-1)}
    return torch.stack([out[m] for m in MEASURES], -1)


def windows(data):
    """Every (time, world) whose next STEPS steps stay inside one attempt, with the phase the simulator was really in."""
    T = len(data["f"]) - STEPS + 1
    k = torch.arange(STEPS, device=data["f"].device)
    t = torch.arange(T, device=k.device)[:, None] + k
    done, ok = data["done"][t], data["ok"][t]  # (T, STEPS, worlds)
    good = ~done[:, :-1].any(1) & ok.all(1)
    ground = data["touch"][t][..., [TAIL, WHEEL, DECK]].any(-1)
    tail, up = data["touch"][t][..., TAIL].bool().any(1), ~ground
    leaves, lands = (~up[:, :-1] & up[:, 1:]).any(1), (up[:, :-1] & ~up[:, 1:]).any(1)
    phase = torch.where(tail | leaves, 1, torch.where(lands, 3, torch.where(up.all(1), 2, 0)))
    where = good.nonzero()
    return t[where[:, 0]], where[:, 1], phase[good]


def timing(prob, truth):
    """For the first real change of each contact flag inside a window: was a change predicted, and how far off in time?"""
    rows = {}
    for i in (FRONT, REAR, TAIL, WHEEL):
        real, said = truth[..., i] > .5, prob[..., i] > .5
        change = real[:, 1:] != real[:, :-1]
        has = change.any(1)
        if has.sum() == 0:
            continue
        at = change[has].float().argmax(1) + 1
        side = real[has][torch.arange(len(at)), at][:, None]
        turned = (said[has] == side) & (torch.arange(STEPS, device=at.device) > 0)
        found, guess = turned.any(1) & (said[has][:, 0] != side[:, 0]), turned.float().argmax(1)
        rows[FLAGS[i]] = (int(has.sum()), float(found.float().mean()), float((guess - at)[found].abs().float().mean() * 20) if found.any() else np.nan)
    return rows


@torch.no_grad()
def nudges(task, env, pi, wm, data, count, size):
    """Same state, two action sequences. Does the model get the direction and size of the change right?"""
    f, ok = data["f"], data["ok"]
    near = ((f >= task.ref.pop - 10) & (f <= task.ref.pop) & ok).nonzero()
    if len(near) == 0:
        return None
    near = near[torch.randint(len(near), (env.n,), device=f.device)]
    s, before, f = pick(data["s"], near[:, 0], near[:, 1]), data["before"][near[:, 0], near[:, 1]], f[near[:, 0], near[:, 1]]
    base = torch.stack([task.ref.act[(f + k).clamp(max=task.ref.T - 1)] for k in range(STEPS)], 1)
    base = base + (data["a"][near[:, 0], near[:, 1]] - task.ref.act[f])[:, None]
    push = torch.zeros_like(base)
    push[:, :4, :12] = size * torch.randn(env.n, 1, 12, device=f.device)
    real, said = [], []
    q, v = task.body.arrays(s)
    for acts in (base, base + push):
        env.sim.write(torch.ones(env.n, dtype=torch.bool, device=f.device), q, v)
        prev = before
        for k in range(STEPS):
            env.sim.step(task.target(acts[:, k]), task.target(prev))
            prev = acts[:, k]
        real.append(task.body.read(env.sim.qpos, env.sim.qvel).map(torch.clone))
        said.append(predict(task, wm, s, acts, before, env.xi)[0].map(lambda x: x[:, -1]))
    rows = {}
    for name, fn in {"height": lambda s: s.bp[:, 2], "pitch": lambda s: torch.asin(s.bR[:, 2, 0].clamp(-1, 1)),
                     "spin": lambda s: torch.atan2(s.bR[:, 1, 0], s.bR[:, 0, 0]), "pelvis height": lambda s: s.p[:, 2]}.items():
        a, b = fn(real[1]) - fn(real[0]), fn(said[1]) - fn(said[0])
        fine = torch.isfinite(a) & torch.isfinite(b)
        a, b = a[fine], b[fine]
        big = a.abs() > a.abs().median()
        rows[name] = (float(torch.corrcoef(torch.stack((a, b)))[0, 1]), float((a[big].sign() == b[big].sign()).float().mean()),
                      float((a * b).sum() / (b * b).sum().clamp(min=1e-12)))
    env.reset(torch.ones(env.n, dtype=torch.bool, device=f.device))
    return rows


def run(path, device="cpu", native=True, worlds=64, steps=160, seed=12345, noise=.1, threads=4, out=None, say=print):
    task, env, pi, wm = load(path, device, native, worlds, seed, threads)
    torch.manual_seed(seed)
    data = record(env, pi, steps, noise)
    t, w, phase = windows(data)
    s = pick(data["s"], t[:, 0], w)
    acts, truth = data["a"][t, w[:, None]], pick(data["n"], t, w[:, None])
    guess, prob = [], []
    for i in torch.arange(len(w), device=w.device).split(4096):
        g, p = predict(task, wm, pick(s, i), acts[i], data["before"][t[i, 0], w[i]], env.xi[w[i]])
        guess.append(g), prob.append(p)
    guess, prob = State(*(torch.cat(x) for x in zip(*guess))), torch.cat(prob)
    model, lazy = gaps(task.body, guess, truth), gaps(task.body, coast(wm, s, STEPS), truth)
    touch = data["touch"][t, w[:, None]]
    say(f"{len(w)} windows from {int(data['done'].sum())} unseen attempts. Median error, then 90th percentile, then (median if nothing accelerated)")
    say(f"{'phase':9} {'windows':>7} {'steps':>5}" + "".join(f" {m:>22}" for m in MEASURES) + "   contact flags right")
    table = np.full((len(PHASES), len(SHOW), len(MEASURES), 3), np.nan)
    for i, name in enumerate(PHASES):
        rows = phase == i
        if rows.sum() < 5:
            say(f"{name:9} {int(rows.sum()):7}   too few to judge")
            continue
        for j, k in enumerate(SHOW):
            e, z = model[rows, k - 1], lazy[rows, k - 1]
            table[i, j] = torch.stack((e.median(0).values, e.quantile(.9, 0), z.median(0).values), -1).cpu()
            right = ((prob[rows, k - 1] > .5) == (touch[rows, k - 1] > .5)).float().mean()
            say(f"{name:9} {int(rows.sum()):7} {k:5}" + "".join(f" {a:7.1f}{b:7.1f} ({c:5.1f})" for a, b, c in table[i, j]) + f"   {float(right):.1%}")
    clock = timing(prob, touch)
    for name, (n, found, off) in clock.items():
        say(f"{name:7} contact changes: {n} seen, {found:.0%} predicted within the window, off by {off:.0f} ms on average")
    response = nudges(task, env, pi, wm, data, worlds, .4)
    if response:
        say(f"Changing the leg targets around the pop, effect after {STEPS} steps, real against predicted:")
        for name, (r, sign, scale) in response.items():
            say(f"  {name:14} correlation {r:+.2f}, right direction in {sign:.0%} of the larger changes, real / predicted size {scale:.2f}")
    if out:
        np.savez_compressed(out, table=table, phases=PHASES, steps=SHOW, measures=MEASURES, columns=("median", "p90", "coast_median"),
                            phase=phase.cpu(), errors=model.cpu(), coast=lazy.cpu(), contact_prob=prob.cpu(), contact=touch.cpu(),
                            timing=repr(clock), response=repr(response))
        say(f"Saved {out}")
    return table, clock, response


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="last.pt from a --algo wm run")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--native", action=argparse.BooleanOptionalAction, default=not torch.cuda.is_available())
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out")
    args = parser.parse_args()
    run(args.checkpoint, args.device, args.native, args.worlds, args.steps, threads=args.threads, out=args.out)


if __name__ == "__main__":
    main()
