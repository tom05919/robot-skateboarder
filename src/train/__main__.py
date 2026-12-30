"""Train the ollie. Writes checkpoints and a plain log to --out, and stops cleanly at the time limit or on SIGTERM.

  python -m src.train --algo wm --ref runs/m3/ref/ollie.npz --out runs/m4/wm0 --max-minutes 55
"""

import argparse
import json
import os
import signal
import time
from pathlib import Path

import torch

from .body import DT, Body
from .env import Env
from .nets import grow
from .ppo import PPO
from .ref import load, stairs
from .task import OBS, SMOOTH, Task
from .wm import WorldTrainer


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add, widths = parser.add_argument, lambda s: tuple(int(x) for x in s.split(","))
    add("--algo", choices=("wm", "ppo"), default="wm")
    add("--ref", default="runs/m3/ref/ollie.npz")
    add("--out", required=True)
    add("--fresh", default="", help="with --init, parts that start untrained anyway, such as pi,ema,critic")
    add("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    add("--init", help="start from the networks in this last.pt, for example after training on an easier reference")
    add("--max-minutes", type=float, default=55, help="wall-clock limit from launch, including setup")
    add("--iterations", type=int, default=10 ** 9)
    add("--num-envs", type=int, default=1024)
    add("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    add("--native", action="store_true", help="step ordinary MuJoCo on CPU threads instead of MuJoCo Warp")
    add("--threads", type=int, default=4, help="CPU threads for --native")
    add("--compile", action=argparse.BooleanOptionalAction, default=torch.cuda.is_available(), help="fuse GPU kernels with torch.compile")
    add("--seed", type=int, default=0)
    add("--lr", type=float, default=4e-4, help="step size. Also replaces the saved one when resuming")
    add("--shares", type=widths, help="with several clips, how many of every so many worlds practice each, such as 1,2")
    add("--pi-hidden", type=widths, default=(1024, 512, 256))
    add("--wm-hidden", type=widths, default=(1024, 1024, 1024))
    add("--contacts", type=int, default=96, help="contact slots per world, pooled over all worlds. Raise it if the log warns, because running out can crash")
    add("--rows", type=int, default=320, help="constraint rows per world")
    add("--start-noise", type=float, default=1., help="scale of the random changes to starting states")
    add("--shoves", type=float, default=0., help="random shoves on the chest per second in each world, 10 to 45 N for 0.1 s")
    add("--smooth", type=float, default=SMOOTH, help="cost of changing motor commands while riding, to stop shaking")
    add("--log-every", type=int, default=20)
    add("--save-minutes", type=float, default=4.)
    group = parser.add_argument_group("world model")
    group.add_argument("--buffer", type=int, default=1000, help="control steps kept per world")
    group.add_argument("--warmup", type=int, default=64, help="control steps before any update")
    group.add_argument("--wm-first", type=int, default=200, help="iterations that train only the world model")
    group.add_argument("--critic-first", type=int, default=0, help="iterations after those that also train the critic, still leaving the policy alone")
    group.add_argument("--pi-lr", type=float, help="step size for the policy, if it should differ from --lr")
    group.add_argument("--keep", type=float, default=0., help="how strongly a policy given with --init keeps its behaviour on flat ground while it learns stairs")
    group.add_argument("--sim-steps", type=int, default=1, help="control steps per iteration")
    group.add_argument("--ema", type=float, default=.995, help="how slowly the saved policy follows the one being trained")
    group.add_argument("--vary", type=float, default=0., help="share of worlds that also make large, slow leg changes")
    group.add_argument("--wm-updates", type=int, default=5)
    group.add_argument("--pi-updates", type=int, default=1)
    group.add_argument("--wm-batch", type=int, default=2048)
    group.add_argument("--pi-batch", type=int, default=2048)
    group = parser.add_argument_group("PPO")
    group.add_argument("--rollout", type=int, default=24)
    group.add_argument("--epochs", type=int, default=5)
    return parser.parse_args(argv)


def save(path, data):
    torch.save(data, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)  # A job killed mid-write leaves the previous file intact.


def policy_file(trainer, args, iteration, minutes):
    """Everything needed to replay the policy elsewhere, including its reference clip."""
    net = {k: v.detach().cpu().clone() for k, v in trainer.deployed().state_dict().items() if k != "spread"}
    return {"policy": net, "hidden": args.pi_hidden, "ref": trainer.ref.raw, "algo": args.algo, "iteration": iteration, "minutes": minutes}


def train(args):
    began = time.time()
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch._dynamo.config.suppress_errors = True  # A failed compile falls back to ordinary PyTorch.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append("signal"))

    last = out / "last.pt"
    old = torch.load(last, map_location=args.device, weights_only=False) if args.resume and last.exists() else None
    body = Body(args.device, stairs=stairs(args.ref))
    ref = load(args.ref, body)
    task = Task(body, ref, args.smooth)
    env = Env(task, args.num_envs, args.native, args.seed + (old["iteration"] if old else 0), scale=args.start_noise, shares=args.shares, shoves=args.shoves,
              threads=args.threads, contacts=args.contacts, rows=args.rows)
    say(f"{time.strftime('%F %T')} {json.dumps(vars(args))}")
    for r in getattr(ref, "parts", [ref]):
        say(f"{r.name}: clip {r.clip} frames, pop {r.pop}, catch {r.catch}, land {r.land}, board rises {r.rise * 100:.1f} cm, an attempt is lost "
            f"if the board is {r.miss * 100:.1f} cm too low or has {r.miss_clear * 100:.1f} cm too little clearance, {ref.stuck:.1%} of starts overlap")
    if args.device.startswith("cuda"):
        say(f"{torch.cuda.get_device_name()}, {torch.cuda.mem_get_info()[1] / 2 ** 30:.0f} GB")
    trainer = (WorldTrainer if args.algo == "wm" else PPO)(env, args)
    start, steps = 0, 0
    source = old or (torch.load(args.init, map_location=args.device, weights_only=False) if args.init else None)
    if source:
        if source["algo"] != args.algo:
            raise ValueError(f"Checkpoint was trained with {source['algo']}")
        if old and "old" in old["parts"]:
            trainer.remember()
        for name, part in trainer.parts().items():
            if old or not (name.startswith("opt") or name in args.fresh.split(",")):
                try:
                    part.load_state_dict(grow(source["parts"][name], OBS) if name in ("pi", "ema") else source["parts"][name])
                except RuntimeError:
                    if old:
                        raise
                    say(f"{name} has a new size, so it starts untrained")
    if old:
        for name, part in trainer.parts().items():
            for g in part.param_groups if name.startswith("opt") else ():
                g["lr"] = args.pi_lr or args.lr if name == "opt_pi" else args.lr
        start, steps, trainer.count, trainer.updates = old["iteration"], old["steps"], old["count"], old["count"]
        if len(old["env"]["lost"]) == len(env.lost):  # Where attempts tend to fail. A longer clip starts that record afresh.
            env.lost.copy_(old["env"]["lost"]), env.seen.copy_(old["env"]["seen"])
        say(f"resumed at iteration {start}. The replay buffer and simulator states start fresh.")
    elif source:
        say(f"networks taken from {args.init}")
        if args.keep:  # A run that already kept to an older policy goes on keeping to that one.
            trainer.remember()
            if "old" in source["parts"]:
                trainer.old.load_state_dict(source["parts"]["old"])
    env.report()

    def checkpoint(i):
        minutes = (time.time() - began) / 60
        light = policy_file(trainer, args, i, minutes)
        save(last, {"algo": args.algo, "args": vars(args), "parts": {k: p.state_dict() for k, p in trainer.parts().items()}, "count": trainer.count,
                    "iteration": i, "steps": steps, "env": env.memory(), "ref": ref.raw})
        save(out / f"policy_{i:06d}.pt", light)
        save(out / "policy.pt", light)
    say(f"setup took {time.time() - began:.0f} s")
    mark, saved, per = time.time(), time.time(), args.num_envs * (args.sim_steps if args.algo == "wm" else args.rollout)
    i, history = start, []
    while i < args.iterations:
        history.append(trainer.iterate())
        i += 1
        steps += per
        if i % args.log_every == 0:
            r = env.report()
            mean = {}
            for k in history[-1]:
                rows = [h[k].float().cpu() for h in history if k in h]
                mean[k] = float(torch.stack(rows).mean())
            now = time.time()
            each, mark, history = (now - mark) / args.log_every, now, []
            text = [f"it {i} {(now - began) / 60:.1f}min {each * 1000:.0f}ms/it {steps / 1e6:.2f}M steps {per / each:.0f}/s"]
            for name in reversed(r["groups"]):
                x = r[name]
                text.append(f"{name} n{x['attempts']:.0f} len {x['length'] * DT:.2f}s pop {x['pop']:.0%} strike {x['strike']:.0%} air {x['air']:.0%} "
                            f"catch {x['catch']:.0%} finish {x['finish']:.0%} clear {x['clearance'] * 100:.1f}cm")
            text.append(f"best {r['top'] * 100:.1f}cm")
            text.append(" ".join(f"{k} {v:.3g}" for k, v in mean.items()))
            text.append("why " + " ".join(f"{k} {v}" for k, v in r["why"].items() if v))
            text.append("lost/0.2s " + " ".join(f"{x:.2f}" for x in r["hard"]))
            if r["bad"] or r["overflow"] or r["slots"] > .8:
                text.append(f"WARNING exploded {r['bad']}, worlds with dropped contacts {r['overflow']}, contact slots {r['slots']:.0%} full")
            say(" | ".join(text))
        spent = (time.time() - began) / 60
        if stop or spent > args.max_minutes:
            break
        if (time.time() - saved) / 60 > args.save_minutes:
            checkpoint(i)
            saved = time.time()
    checkpoint(i)
    say(f"stopped at iteration {i} after {(time.time() - began) / 60:.1f} min ({stop[0] if stop else 'limit reached'}). Saved {last}")
    return trainer


if __name__ == "__main__":
    train(arguments())
