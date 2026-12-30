"""What the policy sees, what it is rewarded for, and when an attempt is lost."""

import torch

from .body import BODY_GROUND, DECK, FEET, FOOT_GROUND, FRONT, REAR, TAIL, TRACKED, WHEEL
from .rot import gap2, heading, mm, mv, six, tv
from .sim import RANGES

SENSOR_SIZES = (29, 29, 3, 3, 29, 2)
OBS = sum(SENSOR_SIZES)
SENSOR_NOISE = (.01, .5, .2, .05, 0., .03)  # Joint angle, joint speed, gyro, gravity direction, previous action, own heading.
WEIGHTS = {"foot_place": 2., "foot_angle": 1., "deck_height": 1., "deck_clear": 1.5, "deck_tilt": 1., "deck_speed": .6, "deck_spin": .3, "deck_heading": 1.2,
           "body_place": 1., "body_angle": .6, "body_speed": .5, "pelvis": .5, "contact": 1.2}
STEP = .1  # Best possible reward for one control step, apart from the bonus below.
STRIKE = 2.  # Extra steps' worth of reward for a tail strike at the right moment. Without it a jump with no strike pays the same.
SMOOTH, QUICK = .5, .05  # Default cost of changing motor commands while riding, and from 0.2 s before the pop to 0.2 s after landing.
LOOSE = 4.  # Cost of each foot that is off the deck when it should be planted. Without it a foot may bounce after landing.
STALL, ROLL = 20., .4  # Cost per m/s that the board is slower than ROLL once it has landed. A foot slapping down can stop it for an instant.
# The cost stops growing at a standstill, so that ending the attempt never pays better.
KICK, APART = 4., 1.  # Cost per m/s that body and board move apart faster than APART while falling down stairs. A stomp that is right on flat ground
# throws the board away when half a metre is still to go.
CAUSES = ("height", "tilt", "foot_strayed", "board_over", "no_pop", "no_air", "stepped_off", "body_down", "turned", "hit_step")  # In the order of Task.lost.


def sense(R, w, q, qd, before, q0):
    """Everything the policy may know about the world: joint sensors, gyro, gravity direction, its own last action, and
    which way its own pelvis faces compared with the start, which a real G1 gets from its motion sensor.

    The arguments are the robot's own rotation, spin and joints. No board quantity can enter, because none is passed.
    """
    return torch.cat((q - q0, qd, tv(R, w), -R[..., 2, :], before, heading(R)[..., :2, 0]), -1)


class Task:
    def __init__(self, body, ref, smooth=SMOOTH):
        self.body, self.ref, self.smooth, dev = body, ref, smooth, body.device
        self.noise = torch.cat([torch.full((n,), x) for n, x in zip(SENSOR_SIZES, SENSOR_NOISE)]).to(dev)
        first = TRACKED.index(FEET[0])
        assert TRACKED[first:first + 2] == FEET
        self.foot_rows = lambda links: (links[0][..., first:first + 2, :], links[1][..., first:first + 2, :, :],
                                        links[2][..., first:first + 2, :], links[3][..., first:first + 2, :])
        lo, hi = (torch.tensor(x, dtype=torch.float32, device=dev) for x in zip(*RANGES.values()))
        self.mid, self.half = (lo + hi) / 2, (hi - lo) / 2
        self.total = sum(WEIGHTS.values())
        s = ref.S
        self.goal_dim = ref.goal.shape[-1]
        self.course = ref.course
        self.ref_tilt = mm(self.course(s.bR).transpose(-1, -2), s.bR)
        t = torch.arange(ref.T, device=dev)
        self.riding = (t < ref.pops - 10) | (t > ref.lands + 10)
        self.landed = t > ref.lands
        falling = [(torch.arange(p.T, device=dev) >= p.catch) & (torch.arange(p.T, device=dev) < p.land) & bool(p.stairs) for p in getattr(ref, "parts", [ref])]
        self.falling = torch.cat(falling).float()
        self.leaving = t > ref.pops + 4  # Even a late pop is off the platform by now.
        self.usual = torch.cat((torch.zeros(1, 29, device=dev), ref.act[1:] - ref.act[:-1]))
        self.usual[ref.firsts] = 0  # Nothing comes before a trick's first frame, not even the end of another trick.
        self.feature_dim = self.features(s).shape[-1]
        self.critic_dim = self.critic(s, torch.arange(ref.T, device=dev), torch.zeros(ref.T, len(RANGES), device=dev)).shape[-1]

    def observe(self, s, before, noisy=True):
        o = sense(s.R, s.w, s.q, s.qd, before, self.body.q0)
        return o + (2 * torch.rand_like(o) - 1) * self.noise if noisy else o

    def context(self, xi):
        return (xi - self.mid) / self.half

    def target(self, a):
        """Joint targets in radians for the PD motors."""
        return torch.maximum(torch.minimum(self.body.q0 + self.body.alpha * a, self.body.hi), self.body.lo)

    def features(self, s):
        """Full state for the learned dynamics and critic, unchanged by where on the ground or which way it all points."""
        b, H = self.body, heading(s.R)
        p, R, slide = b.feet(s)
        corner = p.unsqueeze(-2) + mv(R.unsqueeze(-3), b.corners)
        grip = torch.clamp(.0052 + (corner[..., 0].abs() - .238) * .325, min=.0125)
        near = torch.cat((torch.tanh((corner[..., 2] - grip).flatten(-2) / .01), torch.tanh(b.heights(s, b.stairs) / .01)), -1)
        return torch.cat((s.p[..., 2:], six(mm(H.transpose(-1, -2), s.R)), tv(s.R, s.v), tv(s.R, s.w), s.q, s.qd,
                          s.bp[..., 2:], tv(H, s.bp - s.p), six(mm(H.transpose(-1, -2), s.bR)), tv(s.bR, s.bv), tv(s.bR, s.bw),
                          tv(s.bR, s.v - s.bv), s.tq, s.tqd, p.flatten(-2), six(R).flatten(-2), slide.flatten(-2), near,
                          *([b.ahead(s)] if b.stairs else [])), -1)

    def critic(self, s, f, xi):
        r, b = self.ref, self.body
        links = b.fk(s, b.track_plan)
        place = r.place(s, links)[0]
        foot = b.feet(s, self.foot_rows(links))[0]
        return torch.cat((self.features(s), xi, r.goal[f], r.S.q[f] - s.q, (r.links[0][f] - place).flatten(-2), (r.sole_p[f] - foot).flatten(-2),
                          r.S.bp[f][..., 2:] - s.bp[..., 2:], six(mm(self.ref_tilt[f].transpose(-1, -2), mm(self.course(s.bR).transpose(-1, -2), s.bR)))), -1)

    def reward(self, s, touch, f, a, before, parts=False):
        """Reward for arriving in state s at reference frame f, after action a. `touch` holds contact flags or probabilities."""
        b, r, g = self.body, self.ref, self.ref.S
        near = lambda e2, std: torch.exp(-e2 / std ** 2)
        both = lambda e2, tight, wide: .5 * near(e2, tight) + .5 * near(e2, wide)
        links = b.fk(s, b.track_plan)
        P, R, V = r.place(s, links)
        foot, sole, _ = b.feet(s, self.foot_rows(links))
        trust = r.trust[f]
        H = self.course(s.bR)
        dv = tv(H, s.bv) - tv(self.course(g.bR[f]), g.bv[f])
        up = s.R[..., 2, :] - g.R[f][..., 2, :]
        want = lambda x: torch.stack([x[..., i] for i in (FRONT, REAR, TAIL, WHEEL)], -1)
        flips = r.flips[f]
        spin = ((tv(s.bR, s.bw) - tv(g.bR[f], g.bw[f])) ** 2).sum(-1)
        off = torch.relu(want(touch) - want(r.on_hi[f])) + torch.relu(want(r.on_lo[f]) - want(touch))
        k = {
            "foot_place": (trust * both(((foot - r.sole_p[f]) ** 2).sum(-1), .03, .12) + 1 - trust).mean(-1),
            "foot_angle": (trust * near(gap2(sole, r.sole_R[f]), .35) + 1 - trust).mean(-1),
            "deck_height": both((s.bp[..., 2] - g.bp[f][..., 2]) ** 2, .04, .15),
            "deck_clear": both((b.heights(s).amin(-1).clamp(min=0) - r.clear[f]) ** 2, .03, .1),
            "deck_tilt": both(gap2(mm(H.transpose(-1, -2), s.bR), self.ref_tilt[f]), .2, .7),
            "deck_speed": .5 * near(dv[..., 2] ** 2, .6) + .5 * near((dv[..., :2] ** 2).sum(-1), .5),
            "deck_spin": torch.where(flips, both(spin, 4., 12.), near(spin, 4.)),
            "deck_heading": torch.where(flips, both(gap2(s.bR, g.bR[f]), .4, 1.2), both(gap2(heading(s.bR), heading(g.bR[f])), .15, .6)),
            "body_place": near(((P - r.links[0][f]) ** 2).sum(-1).mean(-1), .2),
            "body_angle": near(gap2(R, r.links[1][f]).mean(-1), .5),
            "body_speed": near(((V - r.links[2][f]) ** 2).sum(-1).mean(-1), 1.),
            "pelvis": near((s.p[..., 2] - g.p[f][..., 2]) ** 2, .1) * near((up ** 2).sum(-1), .3),
            "contact": 1 - (off ** 2).mean(-1),
        }
        torque = b.kp * (self.target(a) - s.q) - b.kd * s.qd
        edge = torch.relu(s.q - b.hi + .015) + torch.relu(b.lo + .015 - s.q)
        cost = {
            "action_rate": torch.where(self.riding[f], self.smooth, QUICK) * ((a - before - self.usual[(f - 1).clamp(min=0)]) ** 2).sum(-1),
            "joint_limit": 5. * edge.sum(-1),
            "torque": .5 * ((torque / b.effort) ** 2).clamp(max=1).mean(-1),
            "loose_foot": LOOSE * torch.relu(r.on_lo[f][..., [FRONT, REAR]] - touch[..., [FRONT, REAR]]).sum(-1),
            "stall": STALL * self.landed[f] * (ROLL - tv(H, s.bv)[..., 0]).clamp(0, ROLL),
            "kick": KICK * self.falling[f] * torch.relu(s.v[..., 2] - s.bv[..., 2] - APART).clamp(max=3.),
            "bad_contact": 2 * touch[..., FOOT_GROUND] + 2 * touch[..., BODY_GROUND] + .5 * touch[..., DECK],
        }
        total = STEP / self.total * (sum(w * k[n] for n, w in WEIGHTS.items()) - sum(cost.values()))
        total = total + STEP * STRIKE * r.strike[f] * touch[..., TAIL]
        return (total, k, cost) if parts else total

    def lost(self, s, touch, f):
        """Signed margins, positive once an attempt is lost, each in units of how soft its edge is in imagination."""
        reach, low = self.ref.drift(s, f)
        g = self.ref.S
        # If the board flips, compare its whole rotation with the reference, and feet only while they belong on the deck.
        flips = self.ref.flips[f]
        reach = reach * ((self.ref.trust[f] > .5) | ~flips[..., None])
        off = (torch.sqrt(gap2(s.bR, g.bR[f]).clamp(min=0) + 1e-6) - 1.4) / .1  # Rounding can make a zero gap slightly negative.
        over = torch.where(flips, off, (.2 - s.bR[..., 2, 2]) / .04)
        round_ = torch.where(flips, off, (gap2(heading(s.bR), heading(g.bR[f])) - .75) / .1)
        return torch.stack((
            ((s.p[..., 2] - g.p[f][..., 2]).abs() - .25 - self.ref.slack[f]) / .02,                 # Rider too low or too high.
            ((s.R[..., 2, 2] - g.R[f][..., 2, 2]).abs() - .4) / .04,              # Rider tipping over.
            (reach.amax(-1) - .25) / .02,                                         # A foot far from its place on the deck.
            over,                                                                 # Board on its side or upside down.
            (low - self.ref.misses[f]) / .01,                                          # Board left on the ground.
            (self.ref.clear[f] - self.body.heights(s).amin(-1) - self.ref.clear_misses[f]) / .01,  # Nose up, but no air under it.
            (touch[..., FOOT_GROUND] - .5) / .1, (touch[..., BODY_GROUND] - .5) / .1,
            round_,                                                               # Board turned about 50 degrees from its path.
            *([torch.where(self.leaving[f], (.003 - self.body.over_steps(s)) / .004, -20.)] if self.body.stairs else [])), -1)  # Touched a step on the way down.

    def over(self, s, touch, f):
        return (self.lost(s, touch, f) > 0).any(-1)

    def fading(self, s, touch, f):
        """Smooth version of `over` for imagined rollouts, as a probability."""
        # A sum of logs, because the compiled gradient of a product divides by each factor and one can be zero.
        return 1 - torch.exp(torch.nn.functional.logsigmoid(-self.lost(s, touch, f)).sum(-1))
