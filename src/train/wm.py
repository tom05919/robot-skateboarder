"""World-model trainer. Learn dynamics from simulator steps, then improve the policy by backpropagating through
32 imagined steps. Method and defaults adapted from BlinkMimic (MIT, see LICENSE-blinkmimic)."""

import copy

import torch
import torch.nn.functional as F

from .body import DIM, FLAGS, flat, unflat
from .nets import HIST, Critic, Policy, World
from .task import OBS, STEP

GAMMA, LAM, HORIZON, WINDOW = .99, .95, 32, 8
CONTACT_LOSS = .1  # Weight of contact prediction next to a state error of one typical change.
WAITING = 80  # Frames before the pop. Earlier than this the rider is only waiting for the cue.


class Buffer:
    """Recent simulator steps, laid out as (time, world)."""

    def __init__(self, steps, n, device):
        self.steps, self.n, self.device, self.size, self.head = steps, n, device, 0, 0
        new = lambda *k, dtype=torch.float32: torch.zeros(steps, n, *k, dtype=dtype, device=device)
        self.x = {"s": new(DIM), "n": new(DIM), "a": new(29), "before": new(29), "touch": new(len(FLAGS)), "f": new(dtype=torch.long),
                  "age": new(dtype=torch.long), "done": new(dtype=torch.bool), "ok": new(dtype=torch.bool)}

    def add(self, step):
        for k, v in self.x.items():
            v[self.head] = flat(step[k]) if k in ("s", "n") else step[k]
        self.head, self.size = (self.head + 1) % self.steps, min(self.size + 1, self.steps)

    def rows(self, age):
        """Storage row of the step that is `age` steps after the oldest one."""
        return (self.head - self.size + age) % self.steps

    def windows(self, batch, k):
        t = torch.randint(self.size - k + 1, (batch, 1), device=self.device) + torch.arange(k, device=self.device)
        w = torch.randint(self.n, (batch, 1), device=self.device).expand(-1, k)
        x = {key: self.x[key][self.rows(t), w] for key in ("s", "n", "a", "before", "touch", "done", "ok")}
        # A step counts while its world has neither restarted nor exploded since the window began.
        going = torch.cumprod(torch.cat((torch.ones(batch, 1, device=self.device), (~x["done"][:, :-1]).float()), 1), 1)
        x["mask"] = going * torch.cumprod(x["ok"].float(), 1)
        x["s"], x["n"], x["world"] = unflat(x["s"][:, 0]), unflat(torch.nan_to_num(x["n"]).clamp(-200, 200)), w[:, 0]
        return x

    def starts(self, batch):
        """States to imagine from, with the sensor history the policy would have had there."""
        t, w = torch.randint(self.size, (batch,), device=self.device), torch.randint(self.n, (batch,), device=self.device)
        row = self.rows(t)
        back = torch.arange(HIST - 1, -1, -1, device=self.device).expand(batch, -1)
        back = torch.minimum(torch.minimum(back, self.x["age"][row, w][:, None]), t[:, None])
        rows, ws = self.rows(t[:, None] - back), w[:, None].expand(-1, HIST)
        return (unflat(self.x["s"][row, w]), self.x["before"][row, w], self.x["f"][row, w], w,
                unflat(self.x["s"][rows, ws]), self.x["before"][rows, ws])


class WorldTrainer:
    def __init__(self, env, args):
        self.env, self.task, self.ref, self.args, dev = env, env.task, env.ref, args, env.device
        t = self.task
        self.pi = Policy(OBS, t.goal_dim, args.pi_hidden).to(dev)
        self.pi.goal_norm.update(self.ref.goal)
        self.ema = copy.deepcopy(self.pi).requires_grad_(False)
        self.wm = World(t.feature_dim, env.xi.shape[-1], args.wm_hidden).to(dev)
        self.critic = Critic(t.critic_dim).to(dev)
        fused = {"fused": True} if dev.startswith("cuda") else {}
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), args.pi_lr or args.lr, betas=(.9, .95), **fused)
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), args.lr, **fused)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), args.lr, **fused)
        self.buffer = Buffer(args.buffer, env.n, dev)
        # Worlds explore by different amounts, so the learned dynamics see both small and large corrections.
        self.explore = torch.linspace(.04, .25, env.n, device=dev)[torch.randperm(env.n, device=dev)][:, None] * ~env.probe[:, None]
        # Some worlds also try slowly varying leg and waist changes, so the learned dynamics see what a different scoop does to the board.
        self.vary = (torch.rand(env.n, device=dev) < args.vary)[:, None] & ~env.probe[:, None]
        self.size = torch.rand(env.n, 1, device=dev) * .5 * .26 / env.body.alpha * (torch.arange(29, device=dev) < 15)
        self.sway = torch.zeros(env.n, 29, device=dev)
        self.count, self.updates, self.old = 0, 0, None
        flat = [(torch.arange(p.T, device=dev) < p.pop - WAITING) | (not p.stairs) for p in getattr(self.ref, "parts", [self.ref])]
        self.flat = torch.cat(flat).float()  # Target frames on flat ground, or waiting for the cue on the platform, which is the same thing.
        # Not `judge`. Its compiled gradient is NaN on the GPU (torch 2.9), though it is fine uncompiled.
        compiled = ("predict", "dream") if args.compile else []
        for name in ("predict", "dream", "judge", "view"):
            fn = getattr(self, "_" + name)
            setattr(self, name, torch.compile(fn, dynamic=False) if name in compiled else fn)
        self.collect(max(WINDOW + 1, args.warmup))

    def remember(self):
        """Keep a copy of the policy as it is now, so that it can go on doing on flat ground what it already does well."""
        self.old = copy.deepcopy(self.ema).requires_grad_(False)

    @torch.no_grad()
    def collect(self, steps):
        env, t = self.env, self.task
        for _ in range(steps):
            goal, base = self.ref.goal[env.f], self.ref.act[env.f]
            self.pi.obs_norm.update(env.history[:, -1])
            a = torch.where(env.probe[:, None], self.ema(env.history, goal, base), self.pi(env.history, goal, base))
            self.sway = .8 * self.sway + .6 * torch.randn_like(a)  # Lasts about five steps, 0.1 s.
            step = env.step((a + self.explore * torch.randn_like(a) + self.vary * self.size * self.sway).clamp(-20, 20))
            self.buffer.add(step)
            s, ok = step["s"], step["ok"]
            self.wm.in_norm.update(torch.cat((t.features(s), step["a"], step["before"], env.xi), -1), ok)
            self.wm.out_norm.update(self.wm.targets(s, step["n"]), ok)
            self.wm.move_norm.update(self.wm.difference(s, step["n"]), ok)

    def _predict(self, s, a, before, xi, truth, touch):
        """One predicted step with its state error and contact error, compared with what the simulator did."""
        s, logits = self.wm(s, self.task.features(s), a, before, xi)
        return s, self.wm.error(s, truth), F.binary_cross_entropy_with_logits(logits, touch, reduction="none").mean(-1)

    def learn_world(self):
        w = self.buffer.windows(self.args.wm_batch, WINDOW)
        s, xi, error, contact = w["s"], self.env.xi[w["world"]], [], []
        for k in range(WINDOW):
            s, e, c = self.predict(s, w["a"][:, k], w["before"][:, k], xi, w["n"].map(lambda x: x[:, k]), w["touch"][:, k])
            error.append(e), contact.append(c)
        error, contact, mask = torch.stack(error, 1), torch.stack(contact, 1), w["mask"]
        self.descend(self.opt_wm, self.wm, ((error + CONTACT_LOSS * contact) * mask).sum() / len(mask))
        mean = (error.detach() * mask).sum(0) / mask.sum(0).clamp(min=1)
        return {"wm_1": mean[0], "wm_8": mean[-1], "wm_contact": (contact.detach() * mask).sum() / mask.sum().clamp(min=1)}

    def descend(self, opt, net, loss):
        """One optimizer step. A non-finite gradient is zeroed on the GPU, without asking the CPU about it."""
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        fine = torch.isfinite(size)
        for p in net.parameters():
            if p.grad is not None:
                p.grad = torch.where(fine, torch.nan_to_num(p.grad), 0.)
        opt.step()
        return size.detach()

    def _dream(self, s, history, before, f, xi):
        """One imagined step. The policy sees only imagined robot sensors, and the learned dynamics carry the board."""
        a = self.pi(history, self.ref.goal[f], self.ref.act[f])
        n, logits = self.wm(s, self.task.features(s), a, before, xi)
        history = torch.cat((history[:, 1:], self.task.observe(n, a)[:, None]), 1)
        return n, torch.sigmoid(logits), a, history, self.ref.next[f]

    def _judge(self, s, touch, f, a, before):
        return self.task.reward(s, touch, f, a, before), self.task.fading(s, touch, f)

    def _view(self, s, f, xi):
        return self.task.critic(s, f, xi)

    def learn_policy(self, move=True):
        """Improve the policy in imagination, then the critic. With `move` off only the critic learns, so that a trained policy is not led by an untrained one."""
        s, before, f, w, past, past_before = self.buffer.starts(self.args.pi_batch)
        xi, batch = self.env.xi[w], len(f)
        history = self.task.observe(past, past_before)
        first = history
        self.wm.requires_grad_(False), self.critic.requires_grad_(False)
        states, touches, frames, acts, befores = [s], [], [f], [], []
        for _ in range(HORIZON):
            befores.append(before)
            s, touch, before, history, f = self.dream(s, history, before, f, xi)
            states.append(s), touches.append(touch), frames.append(f), acts.append(before)
        ahead = [torch.cat(x) for x in zip(*states[1:])]
        reward, fade = self.judge(type(s)(*ahead), torch.cat(touches), torch.cat(frames[1:]), torch.cat(acts), torch.cat(befores))
        reward, fade = reward.view(HORIZON, batch), fade.view(HORIZON, batch)
        alive, gain = torch.ones(batch, device=self.env.device), 0.
        for k in range(HORIZON):
            gain = gain + GAMMA ** k * alive * reward[k]
            alive = alive * (1 - fade[k])
        gain = gain + GAMMA ** HORIZON * alive * self.critic(self.view(s, f, xi))
        drift = torch.zeros((), device=self.env.device)
        if self.old is not None:
            go = lambda pi: pi(first, self.ref.goal[frames[0]], self.ref.act[frames[0]])
            drift = (self.flat[frames[0]] * ((go(self.pi) - go(self.old)) ** 2).sum(-1)).mean()
        size = self.descend(self.opt_pi, self.pi, self.args.keep * drift - gain.mean()) if move else torch.zeros((), device=self.env.device)
        self.wm.requires_grad_(True), self.critic.requires_grad_(True)
        with torch.no_grad():
            riding = self.task.riding[torch.cat(frames[1:])]
            shake = ((torch.cat(acts) - torch.cat(befores)) ** 2).sum(-1)[riding].mean()
            self.updates += move  # A short average at first, so the untrained start does not linger.
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.pi.parameters()), 1 - min(self.args.ema, self.updates / (self.updates + 10)))
            for a, b in zip(self.ema.buffers(), self.pi.buffers()):
                a.copy_(b)
            every = type(s)(*(torch.cat(x) for x in zip(*states)))
            x = self.view(every.map(torch.detach), torch.cat(frames), xi.repeat(HORIZON + 1, 1))
            self.critic.norm.update(x)
            value, reward, fade = self.critic(x).view(HORIZON + 1, batch), reward.detach(), fade.detach()
            target, run = [], value[-1]
            for k in reversed(range(HORIZON)):
                run = reward[k] + GAMMA * (1 - fade[k]) * ((1 - LAM) * value[k + 1] + LAM * run)
                target.append(run)
            target = torch.cat(target[::-1])
        x = x[:len(target)]
        for _ in range(4):
            for rows in torch.randperm(len(target), device=self.env.device).chunk(4):
                loss = F.mse_loss(self.critic(x[rows]), target[rows])
                self.descend(self.opt_v, self.critic, loss)
        return {"dream_reward": reward.mean() / STEP, "dream_alive": alive.detach().mean(), "shake": shake, "pi_grad": size, "value_loss": loss.detach(), "drift": drift.detach()}

    def iterate(self):
        self.collect(self.args.sim_steps)
        for _ in range(self.args.wm_updates):
            out = self.learn_world()
        self.count += 1
        if self.count > self.args.wm_first:
            for _ in range(self.args.pi_updates):
                out.update(self.learn_policy(self.count > self.args.wm_first + self.args.critic_first))
        return out

    def parts(self):
        return {"pi": self.pi, "ema": self.ema, "wm": self.wm, "critic": self.critic, "opt_pi": self.opt_pi, "opt_wm": self.opt_wm, "opt_v": self.opt_v} | ({"old": self.old} if self.old else {})

    def deployed(self):
        return self.ema
