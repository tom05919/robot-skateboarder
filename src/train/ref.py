"""Load a reference clip (runs/m3/ref/ollie.npz format) and turn it into tracking targets and starting states."""

import mujoco as mj
import numpy as np
import torch

from .body import DECK, DT, FLAGS, FOOT_GROUND, FRONT, REAR, TAIL, WHEEL, State
from .rot import heading, log, mm, quat_mat, six, tv

HOLD = 25  # Frames of steady rolling added after the clip.
AHEAD = (1, 2, 3, 4, 6, 8, 12, 16)  # Future reference frames shown to the policy.
# Largest random change to a starting state. Metres, radians, and per second.
NOISE = {"legs": .03, "upper": .06, "joint_speed": .2, "tilt": .03, "stance_x": .015, "stance_y": .01, "stance_yaw": .04,
         "speed": .2, "drift": .05, "spin": .2, "early": .06}
LATE = .05  # Seconds. Down stairs everything falls fast, so being this early or late must not end an attempt in the air.


def rates(x, forward, backward):
    """Central differences. Beside an impact, use only the side that does not cross it."""
    after = np.concatenate([x[1:] - x[:-1], (x[-1] - x[-2])[None]]) / DT
    before = np.concatenate([after[:1], after[:-1]])
    out = (after + before) / 2
    out[forward & ~backward], out[backward & ~forward] = after[forward & ~backward], before[backward & ~forward]
    return out


def turning(quat, forward, backward):
    """World angular velocity with the same rule."""
    R = quat_mat(torch.tensor(quat, dtype=torch.float64))
    step = log(mm(R[1:], R[:-1].transpose(-1, -2))).numpy() / DT
    after, before = np.concatenate([step, step[-1:]]), np.concatenate([step[:1], step])
    out = (after + before) / 2
    out[forward & ~backward], out[backward & ~forward] = after[forward & ~backward], before[backward & ~forward]
    return out


class Ref:
    def __init__(self, source, body, world=False):
        """`source` is a path or a dict of the same arrays, which checkpoints carry so a policy can be replayed alone.
        `world` judges directions along the course even if the board stays level, so clips can share one set of rules."""
        raw = np.load(source, allow_pickle=False) if isinstance(source, (str, bytes)) or hasattr(source, "open") else source
        self.raw = raw = {k: np.array(raw[k]) for k in raw}
        if [str(n).removeprefix("g1_") for n in raw["joint_names"]] != body.names:
            raise ValueError("Reference joints are not in the model's motor order")
        if abs(float(raw["fps"]) - 1 / DT) > 1e-6:
            raise ValueError(f"Reference must be 50 Hz, got {raw['fps']}")
        self.body, dev = body, body.device
        n = len(raw["root_pos"])
        a = {k: np.concatenate([raw[k], np.repeat(raw[k][-1:], HOLD, 0)]) for k in
             ("root_pos", "root_quat", "joint_pos", "board_pos", "board_quat", "front_on", "rear_on", "tail_down", "wheels_down", "foot_weight")}
        roll = np.array([(raw["board_pos"][-1, 0] - raw["board_pos"][-11, 0]) / (10 * DT), 0, 0])
        if "trick" in raw:
            roll[1] = (raw["board_pos"][-1, 1] - raw["board_pos"][-11, 1]) / (10 * DT)
        for k in ("root_pos", "board_pos"):  # The rider holds the last pose and everything keeps rolling.
            a[k][n:] += roll * DT * np.arange(1, HOLD + 1)[:, None]
        self.clip, self.T = n, n + HOLD
        lo, hi = body.lo.cpu().numpy(), body.hi.cpu().numpy()
        self.outside = float(np.maximum(lo - a["joint_pos"], a["joint_pos"] - hi).max())
        a["joint_pos"] = np.clip(a["joint_pos"], lo, hi)
        ground = np.stack([a["tail_down"], a["wheels_down"]]).astype(bool)
        change = (ground[:, 1:] != ground[:, :-1]).any(0)
        hit = np.concatenate([[False], change]), np.concatenate([change, [False]])
        calm = np.zeros(self.T, bool), np.zeros(self.T, bool)
        f = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=dev)
        zero = np.zeros((self.T, 2))
        self.S = s = State(
            f(a["root_pos"]), quat_mat(f(a["root_quat"])), f(rates(a["root_pos"], *calm)), f(turning(a["root_quat"], *calm)),
            f(a["joint_pos"]), f(rates(a["joint_pos"], *calm)), f(a["board_pos"]), quat_mat(f(a["board_quat"])),
            f(rates(a["board_pos"], *hit)), f(turning(a["board_quat"], *hit)), f(zero), f(zero))
        self.trick, self.stairs = str(raw["trick"]) if "trick" in raw else "ollie", int(raw.get("stairs", 0))
        self.name = f"{self.trick} down {self.stairs}" if self.stairs else self.trick
        self.extra = float(raw.get("extra", 0))  # How much faster than on flat ground this clip rolls in.
        if "qvel" in raw:  # A planned motion knows its exact speeds, which matters for a board that turns 25 degrees per step.
            known = np.isfinite(raw["qvel"]).all(1).nonzero()[0]
            exact = body.read(f(raw["qpos"][known]), f(raw["qvel"][known]))
            for x, y in zip(s, exact):
                x[known] = y
        self.speed = float(roll[0])

        # A board that turns over cannot say which way is forward, so then everything is judged along the direction of travel.
        level = bool(s.bR[:, 2, 2].min() > .2 and heading(s.bR)[:, 0, 0].min() > .2)
        self.turns = world or not level  # Whether the course is the world's x axis.
        self.course = (lambda R: torch.eye(3, device=R.device).expand_as(R)) if self.turns else heading
        # Where the rider should be, seen from the board's position and heading. Heights stay absolute.
        self.links = self.place(s, body.fk(s, body.track_plan))
        self.sole_p, self.sole_R, _ = body.feet(s)
        self.trust = f(a["foot_weight"]).clamp(0, 1)
        on = np.zeros((self.T, len(FLAGS)))
        for i, k in ((FRONT, "front_on"), (REAR, "rear_on"), (TAIL, "tail_down"), (WHEEL, "wheels_down")):
            on[:, i] = a[k]
        land = int(np.clip(round(float(raw["t_land"]) / DT), 0, n - 1))
        for i in (FRONT, REAR):  # The planned tre flip hops its front foot just after landing. Once a foot is back, ask it to stay.
            on[land + on[land:, i].argmax():, i] = 1
        near = np.stack([np.roll(np.pad(on, ((1, 1), (0, 0)), "edge"), k, 0)[1:-1] for k in (-1, 0, 1)])
        self.on, self.on_lo, self.on_hi = f(on), f(near.min(0)), f(near.max(0))  # One frame early or late is fine.
        if self.stairs:  # Falling together, a foot can only touch the board by kicking it away. Being close to it is enough until they land.
            self.on_lo[int(round(float(raw["t_catch"]) / DT)):land, FRONT] = self.on_lo[int(round(float(raw["t_catch"]) / DT)):land, REAR] = 0
        # A strike lasts milliseconds and shows up in the step that ends just after it, so give credit around that moment.
        tail = np.maximum(on[:, TAIL], np.roll(on[:, TAIL], 1))
        self.strike = f(np.maximum(tail, .5 * np.maximum(np.roll(tail, 1), np.roll(tail, -1))))
        support = f(on[:, [FRONT, REAR]].mean(1, keepdims=True))
        frame = lambda t: int(np.clip(round(float(raw[t]) / DT), 0, n - 1))
        self.pop, self.catch, self.land = frame("t_pop"), frame("t_catch"), frame("t_land")
        self.rise = float(s.bp[:, 2].max() - s.bp[0, 2])
        # Staying on the ground must count as a miss at the top of the trick, whatever height the reference reaches.
        self.miss = float(np.clip(.7 * self.rise, .05, .15))
        # Lifting the nose raises the board's center with the rear wheels still down, so its lowest point must rise too.
        self.clear = body.heights(s).amin(-1).clamp(min=0)
        self.miss_clear = float(np.clip(.7 * float(self.clear.max()), .02, .12))
        self.next = torch.arange(1, self.T + 1, device=dev).clamp(max=self.T - 1)
        self.act = (s.q[self.next] + body.load * support - body.q0) / body.alpha
        if "target" in raw:  # And its exact motor targets, which lead the pose by a lot during the scoop.
            known = np.isfinite(raw["target"]).all(1).nonzero()[0]
            self.act[known] = (f(raw["target"][known]) - body.q0) / body.alpha
        self.goal = self._goal()
        # The same facts for every frame, so that several clips can be joined end to end.
        each = lambda x: torch.full((self.T,), x, device=dev)
        self.flips, self.last = each(not level), each(self.T - 1)
        self.pops, self.catches, self.lands, self.misses, self.clear_misses = (each(x) for x in (self.pop, self.catch, self.land, self.miss, self.miss_clear))
        fall = torch.relu(-s.bv[:, 2]) * bool(self.stairs)
        self.slack = LATE * torch.nn.functional.max_pool1d(fall[None, None], 7, 1, 3)[0, 0]  # Also a few frames around the landing.
        self.misses, self.clear_misses = self.misses + self.slack, self.clear_misses + self.slack
        self.host = State(*(x.cpu() for x in s))  # Starts are prepared one by one, which is slow if every number comes from the GPU.
        self.firsts, self.clips, self.tricks = torch.zeros(1, dtype=torch.long, device=dev), torch.tensor([n], device=dev), [self.name]

    def place(self, s, links):
        """Link poses and velocities relative to the board's position, heading and speed."""
        P, R, V, _ = links
        H = self.course(s.bR).unsqueeze(-3)
        flat = torch.tensor([1., 1., 0.], device=s.p.device)
        return (tv(H, P - (s.bp * flat).unsqueeze(-2)), mm(H.transpose(-1, -2), R), tv(H, V - (s.bv * flat).unsqueeze(-2)))

    def _goal(self):
        """What the policy is told about the trick. It depends only on the reference frame, never on the simulator."""
        s, t = self.S, torch.arange(self.T, device=self.body.device)
        ahead = (t[:, None] + torch.tensor(AHEAD, device=t.device)).clamp(max=self.T - 1)
        H = heading(s.R).unsqueeze(1)
        # The policy cannot feel how fast it rolls, and a faster roll-in is the same trick. So its instructions leave the extra speed out.
        more = torch.tensor([self.extra, 0., 0.], device=t.device)
        poses = torch.cat((tv(H, s.p[ahead] - s.p[:, None] - more * ((ahead - t[:, None]) * DT).unsqueeze(-1)), six(mm(H.transpose(-1, -2), s.R[ahead])),
                           tv(s.R[ahead], s.v[ahead] - more), tv(s.R[ahead], s.w[ahead]), s.q[ahead], .1 * s.qd[ahead]), -1).flatten(1)
        clock = (t - self.pop).float()[:, None] * DT  # Bumps in time, narrow enough to place a push within a few frames.
        bumps = torch.exp(-((clock - torch.arange(-.4, .81, .06, device=t.device)) / .05) ** 2)
        return torch.cat((poses, bumps), -1)

    def start(self, frame, rng, scale=1.0):
        """A physically usable simulator state near one reference frame, plus the random changes that were made."""
        b, m, s = self.body, self.body.m, self.host
        pick = lambda x: x[frame].numpy().astype(float)
        u = lambda k, size=None: scale * NOISE[k] * rng.uniform(-1, 1, size)
        q, v = np.zeros(m.nq), np.zeros(m.nv)
        legs = np.arange(29) < 12
        joints = np.where(legs, u("legs", 29), u("upper", 29))
        q[b.qadr] = np.clip(pick(s.q) + joints, *m.jnt_range[m.actuator_trnid[:, 0]].T)
        v[b.vadr] = pick(s.qd) + u("joint_speed", 29)
        change = {"stance_x": u("stance_x"), "stance_y": u("stance_y"), "stance_yaw": u("stance_yaw"), "speed": u("speed"),
                  "tilt": u("tilt", 2), "joint_rms": np.sqrt((joints ** 2).mean())}

        def turned(R, rotvec):
            dq, out = np.empty(4), np.empty(4)
            mj.mju_mat2Quat(out, R.ravel())
            angle = np.linalg.norm(rotvec)
            mj.mju_axisAngle2Quat(dq, rotvec / max(angle, 1e-9), angle)
            mj.mju_mulQuat(out, dq, out.copy())
            return out
        along = self.course(s.bR[frame]).cpu().numpy() @ [1., 0, 0]
        q[b.rq:b.rq + 3] = pick(s.p)
        q[b.rq + 3:b.rq + 7] = turned(pick(s.R), np.append(change["tilt"], 0))
        q[b.bq:b.bq + 3] = pick(s.bp) + [change["stance_x"], change["stance_y"], 0]
        q[b.bq + 3:b.bq + 7] = turned(pick(s.bR), np.array([0, 0, change["stance_yaw"]]))
        local = lambda quat, w: quat_mat(torch.tensor(quat)).numpy().T @ w
        v[b.rv:b.rv + 3] = pick(s.v) + along * change["speed"] + u("drift", 3)
        v[b.rv + 3:b.rv + 6] = local(q[b.rq + 3:b.rq + 7], pick(s.w) + u("spin", 3))
        v[b.bv:b.bv + 3] = pick(s.bv) + along * change["speed"]
        v[b.bv + 3:b.bv + 6] = local(q[b.bq + 3:b.bq + 7], pick(s.bw))
        v[b.wheel_v] = v[b.bv:b.bv + 3] @ along / b.wheel_r
        if self.stairs:  # The cue comes at the right moment for the speed it has, give or take, or it would pop in the wrong place.
            change["early"] = u("early") - change["speed"] * max(self.pop - frame, 0) * DT
            q[[b.bq, b.rq]] += change["early"]
        change["overlap"] = self.separate(q)
        return q, v, change

    def separate(self, q, rest=3e-4):
        """Lift the board out of the ground, then the rider out of the board, so a start never stores contact energy."""
        b, m = self.body, self.body.m
        d = self.scratch = getattr(self, "scratch", None) or mj.MjData(m)
        ground, rider = 1 << TAIL | 1 << WHEEL | 1 << DECK, 1 << FRONT | 1 << REAR | 1 << FOOT_GROUND
        for _ in range(8):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_collision(m, d)
            bits, depth = b.table[d.contact.geom[:, 0], d.contact.geom[:, 1]], -np.array(d.contact.dist)
            depth = depth / np.maximum(abs(d.contact.frame[:, 2]), .5)
            up = [max(0., depth[(bits & k) != 0].max(initial=0) - rest) for k in (ground, rider)]
            if max(up) == 0:
                break
            q[[b.bq + 2, b.rq + 2]] += up[0]
            q[b.rq + 2] += up[1]
        return max(up)

    def bank(self, per_frame, seed=0, scale=1.0):
        """Prepared starting states, indexed by frame and copy. Resets during training only pick from this table."""
        rng = np.random.default_rng(seed)
        rows = [[self.start(f, rng, scale) for _ in range(per_frame)] for f in range(self.clip)]
        f = lambda i: torch.tensor(np.array([[r[i] for r in row] for row in rows]), dtype=torch.float32, device=self.body.device)
        self.stuck = float(np.mean([[r[2]["overlap"] > .003 for r in row] for row in rows]))
        return f(0), f(1)

    def drift(self, s, f):
        """Foot placement and board height errors that decide when an attempt is lost."""
        p = self.body.feet(s)[0]
        return torch.sqrt(((p - self.sole_p[f]) ** 2).sum(-1) + 1e-8), self.S.bp[f][..., 2] - s.bp[..., 2]


class Refs(Ref):
    """Several clips end to end. Every frame number belongs to one trick, and `next` never crosses into another."""

    def __init__(self, sources, body):
        self.parts = parts = [Ref(x, body, world=True) for x in sources]
        self.body, dev = body, body.device
        sizes = [p.T for p in parts]
        begin = np.cumsum([0] + sizes[:-1]).tolist()
        self.raw, self.T, self.begin = [p.raw for p in parts], sum(sizes), begin
        for k in ("sole_p", "sole_R", "trust", "on", "on_lo", "on_hi", "strike", "clear", "act", "goal", "flips", "misses", "clear_misses", "slack"):
            setattr(self, k, torch.cat([getattr(p, k) for p in parts]))
        for k in ("next", "last", "pops", "catches", "lands"):
            setattr(self, k, torch.cat([getattr(p, k) + b for p, b in zip(parts, begin)]))
        self.S = State(*(torch.cat(x) for x in zip(*(p.S for p in parts))))
        self.links = tuple(torch.cat(x) for x in zip(*(p.links for p in parts)))
        self.turns, self.course = True, parts[0].course
        self.firsts, self.clips = torch.tensor(begin, device=dev), torch.tensor([p.clip for p in parts], device=dev)
        self.clip, self.tricks = self.T, [p.name for p in parts]

    def start(self, frame, rng, scale=1.0):
        k = int(np.searchsorted(self.begin, frame, "right")) - 1
        return self.parts[k].start(frame - self.begin[k], rng, scale)


def stairs(source):
    """Whether any of these clips needs the world with stairs in it."""
    many = source.split(",") if isinstance(source, str) else source if isinstance(source, (list, tuple)) else [source]
    return any("stairs" in (np.load(x) if isinstance(x, str) else x) for x in many)


def load(source, body):
    """One clip, or several as "a.npz,b.npz" or a list."""
    many = source.split(",") if isinstance(source, str) else source
    return Refs(many, body) if isinstance(many, (list, tuple)) and len(many) > 1 else Ref(many[0] if isinstance(many, (list, tuple)) else many, body)
