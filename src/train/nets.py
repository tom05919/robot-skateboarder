"""Policy, critic and learned dynamics. Structure adapted from BlinkMimic (MIT, see LICENSE-blinkmimic)."""

import torch
import torch.nn as nn

from .body import DT, FLAGS, SUBSTEPS, State
from .rot import exp, log, mm, mv, tv

HIST = 10
OUT = 3 + 3 + 3 + 3 + 29 + 29 + 3 + 3 + 3 + 3 + 2 + 2
PARTS = (3, 3, 3, 3, 29, 29, 3, 3, 3, 3, 2, 2)


def mlp(size, hidden, out, act=nn.ELU, norm=False):
    layers = []
    for h in hidden:
        layers += [nn.Linear(size, h), *([nn.LayerNorm(h)] if norm else []), act()]
        size = h
    return nn.Sequential(*layers, nn.Linear(size, out))


class Norm(nn.Module):
    """Running mean and spread, updated from simulator data without gradients. Bad rows are left out by weight."""

    def __init__(self, dim, eps=1e-2, most=5e7):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps, self.most = eps, most

    @torch.no_grad()
    def update(self, x, keep=None):
        x = x.reshape(-1, x.shape[-1])
        k = torch.ones(len(x), 1, device=x.device) if keep is None else keep.reshape(-1, 1).float()
        x = torch.where(k > 0, x, 0.)
        n = k.sum()
        some = n.clamp(min=1)
        m = (x * k).sum(0) / some
        v = ((x - m) ** 2 * k).sum(0) / some
        total = (self.count + n).clamp(min=1)
        d = m - self.mean
        self.mean += torch.where(n > 0, d * n / total, 0.)
        self.var.copy_(torch.where(n > 0, (self.var * self.count + v * n + d ** 2 * self.count * n / total) / total, self.var))
        self.count.copy_(torch.minimum(self.count + n, torch.tensor(self.most, device=x.device)))

    def std(self):
        return torch.sqrt(self.var + self.eps ** 2)

    def forward(self, x):
        return ((x - self.mean) / self.std()).clamp(-20, 20)


class Policy(nn.Module):
    """Motor targets from robot sensors and the reference clock. The network only adds to the reference's own targets."""

    def __init__(self, obs, goal, hidden=(1024, 512, 256)):
        super().__init__()
        self.enc = mlp(goal, (512, 256), 32)
        self.dec = mlp(32 + obs * HIST, hidden, 29)
        with torch.no_grad():
            self.dec[-1].weight.mul_(.01)
            self.dec[-1].bias.zero_()
        self.obs_norm, self.goal_norm = Norm(obs), Norm(goal)

    def forward(self, history, goal, base):
        """history (B, HIST, obs) newest last, goal and base action from the reference table."""
        z = torch.tanh(self.enc(self.goal_norm(goal)))
        return base + self.dec(torch.cat((z, self.obs_norm(history).flatten(-2)), -1))


def grow(weights, obs):
    """Let a policy trained with fewer sensors accept new ones at the end of the list. It ignores them until trained."""
    old = len(weights["obs_norm.mean"])
    if old == obs:
        return weights
    out, extra = dict(weights), obs - old
    first = weights["dec.0.weight"]
    rows = first[:, 32:].unflatten(1, (HIST, old))
    out["dec.0.weight"] = torch.cat((first[:, :32], torch.cat((rows, rows.new_zeros(len(first), HIST, extra)), -1).flatten(1)), 1)
    out["obs_norm.mean"] = torch.cat((weights["obs_norm.mean"], first.new_zeros(extra)))
    out["obs_norm.var"] = torch.cat((weights["obs_norm.var"], first.new_ones(extra)))
    return out


class Critic(nn.Module):
    def __init__(self, dim, hidden=(512, 256, 128)):
        super().__init__()
        self.net, self.norm = mlp(dim, hidden, 1), Norm(dim)

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)


# Smallest error treated as one unit, in the order of PARTS, and how much each part counts in the loss.
FLOOR = (3e-3, 5e-3, 2e-2, 5e-2, 3e-3, 5e-2, 2e-3, 5e-3, 2e-2, 1e-1, 3e-3, 2e-1)
WEIGHT = (1, 1, 1, 1, 1, 1, 4, 4, 4, 4, .5, .25)
# Velocity changes over 32 semi-implicit substeps, so the average velocity leans this much toward the new one.
LEAN = (SUBSTEPS + 1) / (2 * SUBSTEPS)


class World(nn.Module):
    """Predicts the next robot and board state and which contacts happen on the way. Used only in training."""

    def __init__(self, features, xi, hidden=(1024, 1024, 1024)):
        super().__init__()
        size = features + 58 + xi
        self.net = mlp(size, hidden, OUT + len(FLAGS), act=nn.SiLU, norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm, self.out_norm, self.move_norm = Norm(size), Norm(OUT, 1e-4), Norm(OUT, 1e-4)
        spread = lambda v: torch.cat([torch.full((n,), float(x)) for n, x in zip(PARTS, v)])
        self.register_buffer("floor", spread(FLOOR))
        self.register_buffer("weight", spread(WEIGHT) / spread(WEIGHT).mean())

    @staticmethod
    def coast(s, v, w, qd, bv, bw, tqd):
        """Position changes implied by the old and new velocities alone, each in its own body's axes."""
        a, b = DT * (1 - LEAN), DT * LEAN
        return (tv(s.R, a * s.v + b * v), tv(s.R, a * s.w + b * w), a * s.qd + b * qd,
                tv(s.bR, a * s.bv + b * bv), tv(s.bR, a * s.bw + b * bw), a * s.tqd + b * tqd)

    @staticmethod
    def difference(s, n):
        """Change from s to n in the body axes of s, in the order of PARTS."""
        return torch.cat((tv(s.R, n.p - s.p), log(mm(s.R.transpose(-1, -2), n.R)), tv(s.R, n.v - s.v), tv(s.R, n.w - s.w), n.q - s.q,
                          n.qd - s.qd, tv(s.bR, n.bp - s.bp), log(mm(s.bR.transpose(-1, -2), n.bR)), tv(s.bR, n.bv - s.bv),
                          tv(s.bR, n.bw - s.bw), n.tq - s.tq, n.tqd - s.tqd), -1)

    def targets(self, s, n):
        """What the network should output: velocity changes, and only the part of each move that coasting misses."""
        d = list(self.difference(s, n).split(PARTS, -1))
        for i, x in zip((0, 1, 4, 6, 7, 10), self.coast(s, n.v, n.w, n.qd, n.bv, n.bw, n.tqd)):
            d[i] = d[i] - x
        return torch.cat(d, -1)

    def integrate(self, s, d):
        dp, dr, dv, dw, dq, dqd, bp, br, bv, bw, tq, tqd = d.split(PARTS, -1)
        v, w, qd, V, W, tqd = s.v + mv(s.R, dv), s.w + mv(s.R, dw), s.qd + dqd, s.bv + mv(s.bR, bv), s.bw + mv(s.bR, bw), s.tqd + tqd
        c = self.coast(s, v, w, qd, V, W, tqd)
        return State(s.p + mv(s.R, dp + c[0]), mm(s.R, exp(dr + c[1])), v, w, s.q + dq + c[2], qd,
                     s.bp + mv(s.bR, bp + c[3]), mm(s.bR, exp(br + c[4])), V, W, s.tq + tq + c[5], tqd)

    def forward(self, s, features, a, before, xi):
        y = self.net(self.in_norm(torch.cat((features, a, before, xi), -1)))
        return self.integrate(s, y[..., :OUT] * self.out_norm.std() + self.out_norm.mean), y[..., OUT:]

    def error(self, guess, truth):
        """Squared error per window step, in units of a typical change and weighted toward the board."""
        e = self.difference(truth, guess) / torch.maximum(self.move_norm.std(), self.floor)
        return (e ** 2 * self.weight).mean(-1)
