"""PPO in the same environment, with the same policy inputs and rewards. The critic alone sees the board."""

import torch
import torch.nn as nn

from .nets import Critic, Policy
from .task import OBS, STEP

GAMMA, LAM, CLIP, ENTROPY, KL, SPREAD = .99, .95, .2, .002, .02, .2


class PPO:
    def __init__(self, env, args):
        self.env, self.task, self.ref, self.args, dev = env, env.task, env.ref, args, env.device
        self.pi = Policy(OBS, self.task.goal_dim, args.pi_hidden).to(dev)
        self.pi.goal_norm.update(self.ref.goal)
        self.pi.spread = nn.Parameter(torch.full((29,), SPREAD, device=dev).log())
        self.critic = Critic(self.task.critic_dim).to(dev)
        self.opt = torch.optim.Adam([{"params": self.pi.parameters()}, {"params": self.critic.parameters(), "lr": 1e-3}], args.lr)
        self.count = 0
        self.rescale(self.collect())

    def act(self, history, f):
        mean = self.pi(history, self.ref.goal[f], self.ref.act[f])
        return torch.distributions.Normal(mean, self.pi.spread.exp().clamp(.03, .6), validate_args=False)

    @torch.no_grad()
    def collect(self):
        env, rows = self.env, []
        for _ in range(self.args.rollout):
            f, history = env.f, env.history
            x = self.task.critic(env.state, f, env.xi)
            d = self.act(history, f)
            a = torch.where(env.probe[:, None], d.mean, d.sample()).clamp(-20, 20)
            step = env.step(a)
            after = self.task.critic(step["n"].map(torch.nan_to_num), step["f1"], env.xi)
            rows.append({"history": history, "f": f, "a": a, "logp": d.log_prob(a).sum(-1), "mean": d.mean, "x": x, "after": after, "reward": step["reward"],
                         "over": step["over"].float(), "done": step["done"].float(), "use": ~env.probe & step["ok"]})
        out = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        out["spread"] = d.stddev[0]
        return out

    def rescale(self, r):
        """Update input scales only between rollouts, so old and new action probabilities stay comparable."""
        self.pi.obs_norm.update(r["history"][..., -1, :]), self.critic.norm.update(r["x"])

    def iterate(self):
        r = self.collect()
        self.count += 1
        with torch.no_grad():
            value, after = self.critic(r["x"]), self.critic(r["after"])
            gain, run = torch.zeros_like(value), 0.
            for k in reversed(range(len(value))):  # Reaching the end of the clip is not a failure, so its value still counts.
                delta = r["reward"][k] + GAMMA * (1 - r["over"][k]) * after[k] - value[k]
                gain[k] = run = delta + GAMMA * LAM * (1 - r["done"][k]) * run
            r["target"] = gain + value
            use = r["use"].float()
            mean = (gain * use).sum() / use.sum().clamp(min=1)
            r["gain"] = (gain - mean) / torch.sqrt(((gain - mean) ** 2 * use).sum() / use.sum().clamp(min=1) + 1e-8)
        spread = r.pop("spread")
        r = {k: v.flatten(0, 1) for k, v in r.items()}
        for _ in range(self.args.epochs):
            for i in torch.randperm(len(r["f"]), device=self.env.device).chunk(4):
                use, d = r["use"][i].float(), self.act(r["history"][i], r["f"][i])
                share = use / use.sum().clamp(min=1)
                ratio = torch.exp((d.log_prob(r["a"][i]).sum(-1) - r["logp"][i]).clamp(-10, 10))
                g = r["gain"][i]
                policy = -(torch.minimum(ratio * g, ratio.clamp(1 - CLIP, 1 + CLIP) * g) * share).sum()
                fit = ((self.critic(r["x"][i]) - r["target"][i]) ** 2 * share).sum()
                loss = policy + fit - ENTROPY * d.entropy().sum(-1).mean()
                with torch.no_grad():
                    kl = (((spread ** 2 + (d.mean - r["mean"][i]) ** 2) / (2 * d.stddev ** 2) + (d.stddev / spread).log() - .5).sum(-1) * share).sum()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for net in (self.pi, self.critic):
                    size = nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    for p in net.parameters():
                        p.grad = torch.where(torch.isfinite(size), torch.nan_to_num(p.grad), 0.)
                self.opt.step()
            if float(kl) > 3 * KL:
                break
        # One adjustment per rollout. Adjusting on every minibatch swings the rate by 100x inside each iteration.
        group, far = self.opt.param_groups[0], float(kl)
        group["lr"] = max(1e-5, group["lr"] / 1.5) if far > 2 * KL else min(1e-3, group["lr"] * 1.5) if far < KL / 2 else group["lr"]
        self.rescale(r)
        return {"reward": r["reward"].mean() / STEP, "value_loss": fit.detach(), "kl": kl, "lr": torch.tensor(group["lr"]),
                "spread": self.pi.spread.exp().mean().detach()}

    def parts(self):
        return {"pi": self.pi, "critic": self.critic, "opt": self.opt}

    def deployed(self):
        return self.pi
