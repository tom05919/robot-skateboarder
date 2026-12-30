"""Save a trained policy as plain numpy arrays, so the demo and final scoring need no torch. One policy may know several tricks.

  python -m src.train.export runs/m4/cue/policy.pt --out runs/m4/ollie_policy.npz
"""

import argparse

import numpy as np
import torch

from .body import Body
from .nets import HIST, grow
from .ref import Ref, stairs
from .task import OBS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--starts", type=int, default=400, help="recorded starting states to include")
    a = parser.parse_args()
    file = torch.load(a.policy, map_location="cpu", weights_only=False)
    body = Body(stairs=stairs(file["ref"]))
    w, tricks, data = grow(file["policy"], OBS), [], {}
    for raw in file["ref"] if isinstance(file["ref"], list) else [file["ref"]]:
        ref = Ref(raw, body)
        starts = [ref.start(0, np.random.default_rng(90_000 + i), 1.) for i in range(a.starts)]
        q, v, _ = ref.start(0, np.random.default_rng(0), 0.)
        goal = ref.goal.numpy()
        # The instructions stay constant while riding. Wait on the third frame, and jump to the last constant one on the cue.
        wait, hold = 2, 2
        while abs(goal[hold + 1] - goal[wait]).max() < 1e-3:
            hold += 1
        one = dict(goal=goal, act=ref.act.numpy(), wait=wait, hold=hold, pop=ref.pop, land=ref.land, pop_x=float(ref.S.bp[ref.pop, 0]), start_q=q, start_v=v,
                   starts_q=np.array([s[0] for s in starts]), starts_v=np.array([s[1] for s in starts]))
        data |= {f"{ref.name}.{k}": x for k, x in one.items()} | {f"{ref.name}.stairs": ref.stairs}
        tricks.append(ref.name)
        print(f"{a.out}: {ref.name}, {len(goal)} frames, pops {(ref.pop - hold) * .02:.2f} s after the cue, {a.starts} recorded starts")
    np.savez_compressed(a.out, tricks=tricks, q0=body.q0.numpy(), alpha=body.alpha.numpy(), lo=body.lo.numpy(), hi=body.hi.numpy(), hist=HIST,
                        iteration=file["iteration"], **data, **{f"w.{k}": x.numpy() for k, x in w.items()})


if __name__ == "__main__":
    main()
