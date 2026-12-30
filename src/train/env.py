"""Training environment: prepared starts, one 20 ms step, episode ends, and progress measured in the real simulator."""

import torch

from .body import DECK, DT, FRONT, REAR, TAIL, WHEEL, flat
from .nets import HIST
from .sim import VARIANTS, make_sim, sample_variants
from .task import CAUSES, OBS

BIN = 10        # Frames per practice section, 0.2 s.
FIRST = .25     # Share of ordinary resets that start at the very first frame. Probe worlds always do.
FAILING = .4    # Share that starts shortly before sections where attempts are being lost.
SHOVE_N, SHOVE_STEPS = (10., 45.), 5  # Strength in newtons, and length in control steps, 0.1 s.
STAGES = ("attempts", "length", "pop", "air", "catch", "finish", "clearance", "strike")


class Env:
    def __init__(self, task, n, native=False, seed=0, copies=32, varied=True, probes=None, scale=1., shares=None, shoves=0., **kw):
        self.task, self.body, self.ref, self.n = task, task.body, task.ref, n
        self.device = dev = self.body.device
        self.sim = make_sim(self.body, n, sample_variants(min(n, VARIANTS), seed) if varied else None, native, **kw)
        self.xi = task.context(self.sim.xi)
        self.bank = self.ref.bank(copies, seed, scale)
        self.copies = copies
        self.probe = torch.arange(n, device=dev) < (n // 8 if probes is None else probes)  # Always full attempts, no exploration noise.
        zeros = lambda *k, dtype=torch.float32: torch.zeros(n, *k, dtype=dtype, device=dev)
        self.shoves, self.pushed = shoves, zeros(dtype=torch.long)  # Shoves per second in each world, and steps left of the current one.
        self.f, self.age = zeros(dtype=torch.long), zeros(dtype=torch.long)
        self.before, self.history = zeros(29), zeros(HIST, OBS)
        self.full, self.struck, self.landed = (zeros(dtype=torch.bool) for _ in range(3))
        self.air, self.best, self.peak = zeros(), zeros(), zeros()
        r = self.ref
        self.count = len(r.tricks)
        turn = torch.tensor([k for k, s in enumerate(shares or [1] * self.count) for _ in range(s)], device=dev)
        self.trick = turn[torch.arange(n, device=dev) % len(turn)]  # Each world practices one trick.
        bins = (r.clip - 1) // BIN + 1
        middle = torch.arange(bins, device=dev) * BIN + BIN // 2
        self.mine = torch.stack([(middle >= a) & (middle < a + c + BIN // 2) for a, c in zip(r.firsts, r.clips)]).float()
        self.lost, self.seen = torch.ones(bins, device=dev), torch.full((bins,), 20., device=dev)
        self.tally = torch.zeros(2 * self.count, len(STAGES), device=dev)  # Per trick, full attempts with exploration noise, then probes.
        self.why = torch.zeros(len(CAUSES), device=dev)  # What ended attempts. One attempt can have several causes.
        self.top, self.bad = torch.zeros((), device=dev), torch.zeros((), device=dev)
        self.reset(torch.ones(n, dtype=torch.bool, device=dev))

    def frames(self):
        """Where each reset starts: the first frame, shortly before a common failure, or anywhere."""
        n, dev = self.n, self.device
        first, clip = self.ref.firsts[self.trick], self.ref.clips[self.trick]
        rate = self.lost / self.seen.clamp(min=1)
        lead = torch.zeros_like(rate)
        lead[:-1] += rate[1:]
        lead[:-2] += rate[2:]
        lead[0] += rate[0]
        section = torch.multinomial((lead + 1e-6) * self.mine, n, replacement=True)[self.trick, torch.arange(n, device=dev)]
        near = section * BIN + torch.randint(BIN, (n,), device=dev)
        anywhere = first + (torch.rand(n, device=dev) * (clip - BIN)).long()
        u = torch.rand(n, device=dev)
        f = torch.where(u < FAILING, torch.maximum(torch.minimum(near, first + clip - 1), first), anywhere)
        return torch.where(self.probe | (u > 1 - FIRST), first, f)

    def reset(self, mask):
        f = self.frames()
        copy = torch.randint(self.copies, (self.n,), device=self.device)
        self.sim.write(mask, self.bank[0][f, copy], self.bank[1][f, copy])
        k = mask[:, None]
        self.f = torch.where(mask, f, self.f)
        self.age = torch.where(mask, 0, self.age)
        first = self.ref.firsts[self.trick]
        self.before = torch.where(k, self.ref.act[torch.maximum(f - 1, first)], self.before)
        self.full = torch.where(mask, f == first, self.full)
        for x in (self.struck, self.landed):
            x &= ~mask
        for x in (self.air, self.best, self.peak):
            x.masked_fill_(mask, 0.)
        self.state = self.body.read(self.sim.qpos, self.sim.qvel).map(torch.clone)
        o = self.task.observe(self.state, self.before)
        fresh = (self.age == 0)[:, None, None]
        self.history = torch.where(fresh, o[:, None].expand_as(self.history), torch.cat((self.history[:, 1:], o[:, None]), 1))

    def step(self, a):
        t, r, s, f, before = self.task, self.ref, self.state, self.f, self.before
        pushed = self.shove() if self.shoves else torch.zeros_like(self.probe)
        self.sim.step(t.target(a), t.target(before))
        n, touch = self.body.read(self.sim.qpos, self.sim.qvel).map(torch.clone), self.sim.flags.float()
        # A foot can skip off the deck and back within one step. As a share of the step, that still costs something.
        touch[:, [FRONT, REAR]] = self.sim.planted
        ok = (flat(n).abs() < 200).all(-1)  # False for NaN too. An exploded world is dropped, never learned from.
        f1 = r.next[f]
        margins = t.lost(n, touch, f1)
        reward, over = torch.where(ok, t.reward(n, touch, f1, a, before), 0.), (margins > 0).any(-1) | ~ok
        done = over | (f1 >= r.last[f1])
        out = {"s": s, "n": n, "a": a, "before": before, "f": f, "f1": f1, "touch": touch, "reward": reward, "over": over, "done": done,
               "ok": ok & ~pushed, "age": self.age}  # Nothing the model sees explains a shove, so it must not learn from those steps.
        self.why[:margins.shape[-1]] += (margins > 0).sum(0)
        self._progress(n, touch, f1, over, done, ok)
        self.f, self.age, self.before = f1, self.age + 1, a
        self.reset(done)
        return out

    def shove(self):
        """Push some riders on the chest, level and from any side. Probe worlds are left alone. Returns who is being pushed."""
        n, dev = self.n, self.device
        fresh = (torch.rand(n, device=dev) < self.shoves * DT) & (self.pushed == 0) & ~self.probe
        way, size = 2 * torch.pi * torch.rand(n, device=dev), SHOVE_N[0] + (SHOVE_N[1] - SHOVE_N[0]) * torch.rand(n, device=dev)
        force = torch.stack((way.cos(), way.sin(), torch.zeros(n, device=dev)), -1) * size[:, None]
        self.pushed = torch.where(fresh, SHOVE_STEPS, (self.pushed - 1).clamp(min=0))
        on = self.pushed > 0
        self.sim.shove.copy_(torch.where(on[:, None], torch.where(fresh[:, None], force, self.sim.shove), 0.))
        return on

    def _progress(self, n, touch, f1, over, done, ok):
        r = self.ref
        up = (touch[:, [TAIL, WHEEL, DECK]].sum(-1) == 0) & ok
        self.air = torch.where(up, self.air + 1, 0.)
        self.struck |= (touch[:, TAIL] > 0) & (self.best < 4)
        self.best = torch.maximum(self.best, self.air)
        self.peak = torch.where(up, torch.maximum(self.peak, self.body.heights(n, self.body.stairs).amin(-1)), self.peak)
        flew = (self.best >= 4) & (self.peak >= .05) & self.struck
        self.landed |= flew & (touch[:, [FRONT, REAR, WHEEL]].amin(-1) > 0) & ~over & (f1 >= r.catches[f1])
        row = torch.stack((torch.ones_like(self.peak), self.age + 1., (f1 >= r.pops[f1]).float(), flew.float(), self.landed.float(),
                           (self.landed & ~over).float(), self.peak, self.struck.float()), -1)
        ends = (done & self.full)[:, None] * row
        self.tally.index_add_(0, self.trick + self.count * self.probe, ends)
        self.top = torch.maximum(self.top, (self.peak * (done & self.full)).amax())
        self.bad += (~ok).sum()
        section = (f1 // BIN).clamp(max=len(self.lost) - 1)
        self.lost = (.999 * self.lost).index_add(0, section, over.float())
        self.seen = (.999 * self.seen).index_add(0, section, torch.ones_like(self.peak) / BIN)

    def report(self):
        """Progress since the last report, as plain numbers. The only place that waits for the GPU."""
        total = self.tally.tolist()
        out = {}
        names = [f"{kind} {t}" if self.count > 1 else kind for kind in ("explore", "probe") for t in self.ref.tricks]
        for name, row in zip(names, total):
            count = max(row[0], 1)
            out.setdefault("groups", []).append(name)
            out[name] = {k: (v if k == "attempts" else v / count) for k, v in zip(STAGES, row)}
        out.update(top=float(self.top), bad=int(self.bad), overflow=int((self.sim.overflow != 0).sum()),
                   slots=float(self.sim.used) / self.sim.slots,
                   why=dict(zip(CAUSES, self.why.int().tolist())), hard=[round(x, 2) for x in (self.lost / self.seen.clamp(min=1)).tolist()])
        self.tally.zero_(), self.why.zero_(), self.top.zero_(), self.bad.zero_(), self.sim.overflow.zero_(), self.sim.used.zero_()
        return out

    def memory(self):
        return {"lost": self.lost, "seen": self.seen}
