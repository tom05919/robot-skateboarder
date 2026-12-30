"""The compiled robot and board as torch constants: state layout, forward kinematics and contact labels."""

from typing import NamedTuple

import mujoco as mj
import numpy as np
import torch

from ..board import WHEELS
from ..g1 import build
from ..ride import HZ, START, SUBSTEPS
from ..stairs import LANE, MOST, RUN, height
from .rot import axis_mat, mat_quat, mm, mv, quat_mat, tv

DT = .02
# Contact flags as bits, in this order everywhere.
FLAGS = ("front", "rear", "foot_ground", "body_ground", "tail", "wheels", "deck_ground")
FRONT, REAR, FOOT_GROUND, BODY_GROUND, TAIL, WHEEL, DECK = range(7)
TRACKED = ["pelvis", *(f"{s}_{b}_link" for b in ("hip_roll", "knee", "ankle_roll", "shoulder_roll", "elbow", "wrist_yaw")
                       for s in ("left", "right")), "torso_link"]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]  # Regular stance, so the left foot is in front.


class State(NamedTuple):
    """Robot pelvis and joints, then board and truck hinges. Velocities use world axes. Wheel spin is left out
    because the wheels carry about 0.3% of the rolling inertia and otherwise just follow the board's speed."""
    p: torch.Tensor
    R: torch.Tensor
    v: torch.Tensor
    w: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    bp: torch.Tensor
    bR: torch.Tensor
    bv: torch.Tensor
    bw: torch.Tensor
    tq: torch.Tensor
    tqd: torch.Tensor

    def map(self, fn):
        return State(*(fn(x) for x in self))


SIZES = (3, 9, 3, 3, 29, 29, 3, 9, 3, 3, 2, 2)
DIM = sum(SIZES)


def flat(s):
    return torch.cat([x.flatten(-2) if i in (1, 7) else x for i, x in enumerate(s)], -1)


def unflat(x):
    parts = x.split(SIZES, -1)
    return State(*(y.unflatten(-1, (3, 3)) if i in (1, 7) else y for i, y in enumerate(parts)))


def contact_table(m):
    """Bitmask for every pair of geoms, with the same labels as src.ride.trial."""
    wheels = {m.joint(w).bodyid[0] for w in WHEELS}
    board, kind = m.body("board").id, []
    for g in range(m.ngeom):
        name, body = m.geom(g).name, m.geom_bodyid[g]
        kind.append("ground" if name == "ground" or name.startswith("stair") else "wheel" if body in wheels else
                    ("tail" if name == "tail" else "deck") if m.body_rootid[body] == board else
                    "front" if name.startswith("g1_left_foot") else "rear" if name.startswith("g1_right_foot") else "body")
    bits = {("front", "deck"): FRONT, ("front", "tail"): FRONT, ("rear", "deck"): REAR, ("rear", "tail"): REAR,
            ("front", "ground"): FOOT_GROUND, ("rear", "ground"): FOOT_GROUND, ("body", "ground"): BODY_GROUND,
            ("tail", "ground"): TAIL, ("wheel", "ground"): WHEEL, ("deck", "ground"): DECK}
    table = np.zeros((m.ngeom, m.ngeom), np.int32)
    for i, a in enumerate(kind):
        for j, b in enumerate(kind):
            bit = bits.get((a, b), bits.get((b, a)))
            table[i, j] = 0 if bit is None else 1 << bit
    return table


class Body:
    def __init__(self, device="cpu", model=None, stairs=False):
        self.device, self.stairs = device, stairs
        self.m = m = model or build(HZ, stairs)
        m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_ENERGY)  # Bookkeeping only. Skipping it saves time.
        f = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=device)
        joints = m.actuator_trnid[:, 0]
        self.names = [m.actuator(i).name.removeprefix("g1_") for i in range(m.nu)]
        self.qadr, self.vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.bq, self.bv = m.joint("deck").qposadr[0], m.joint("deck").dofadr[0]
        self.rq, self.rv = m.joint("g1_floating_base_joint").qposadr[0], m.joint("g1_floating_base_joint").dofadr[0]
        trucks = [m.joint(n) for n in ("front_pivot", "rear_pivot")]
        self.tq, self.tv = [j.qposadr[0] for j in trucks], [j.dofadr[0] for j in trucks]
        self.wheel_v = [m.joint(w).dofadr[0] for w in WHEELS]
        self.wheel_r = m.geom(WHEELS[0]).size[0]
        start = np.load(START)
        self.start = start["qpos"]
        self.q0 = f(self.start[self.qadr])
        # Motors are springs, so standing still needs targets a little beyond the pose. This offset holds the crouch.
        self.load = f(start["target"] - self.start[self.qadr])
        self.kp, self.kd, self.effort = f(m.actuator_gainprm[:, 0]), f(-m.actuator_biasprm[:, 2]), f(m.actuator_forcerange[:, 1])
        self.alpha = .25 * self.effort / self.kp  # Radians per unit action, as in mjlab.
        self.lo, self.hi = f(m.jnt_range[joints].T)
        self.table = contact_table(m)

        self.links = {m.body(b).name.removeprefix("g1_"): b for b in range(m.nbody) if m.body(b).name.startswith("g1_")}
        self.track_plan = self._plan(TRACKED)
        self.feet_plan = self._plan(FEET)
        foot = m.site("g1_left_foot")
        assert np.allclose(foot.pos, m.site("g1_right_foot").pos) and np.allclose(foot.quat, [1, 0, 0, 0])
        self.sole = f(foot.pos)
        self.corners = f([[x, y, .002] for x in (.07, -.094) for y in (.03, -.03)])  # Of the shoe, from its site.
        points = []
        for name in ("tail", "nose"):
            g = m.geom(name).id
            a, n, r = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]], np.empty(9)
            mj.mju_quat2Mat(r, m.geom_quat[g])
            v = m.mesh_vert[a:a + n] @ r.reshape(3, 3).T + m.geom_pos[g]
            points.append(v)
        self.kicks = f(np.stack(points))  # Tail then nose hull points in the board frame.
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        self.wheels = f(np.stack([d.geom(w).xpos - d.body("board").xpos for w in WHEELS]))
        self.ride_z = float(self.start[self.bq + 2])

    def _plan(self, names):
        """Group the links needed for `names` by depth so each level is one batched product."""
        m, depth = self.m, {self.links["pelvis"]: 0}

        def visit(b):
            if b not in depth:
                assert m.body_jntnum[b] == 1 and not m.jnt_pos[m.body_jntadr[b]].any()
                depth[b] = visit(m.body_parentid[b]) + 1
            return depth[b]
        for n in names:
            visit(self.links[n])
        order = sorted(depth, key=lambda b: (depth[b], b))
        where, levels = {b: i for i, b in enumerate(order)}, []
        joint = {j: i for i, j in enumerate(m.actuator_trnid[:, 0])}
        f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=self.device)
        for k in range(1, max(depth.values()) + 1):
            bs = [b for b in order if depth[b] == k]
            js = [m.body_jntadr[b] for b in bs]
            levels.append(([where[m.body_parentid[b]] for b in bs], [joint[j] for j in js], f32(m.jnt_axis[js]),
                           f32(m.body_pos[bs]), quat_mat(f32(m.body_quat[bs]))))
        return levels, [where[self.links[n]] for n in names]

    def fk(self, s, plan):
        """World position, rotation, linear and angular velocity of the planned links."""
        levels, out = plan
        q, qd = s.q.unbind(-1), s.qd.unbind(-1)
        # Lists and stacks rather than index tensors, because their gradients need no scatter when compiled.
        P, R, V, W = [s.p], [s.R], [s.v], [s.w]
        for parent, joint, axis, pos, rot in levels:
            Pp, Vp, Wp = (torch.stack([x[i] for i in parent], -2) for x in (P, V, W))
            Rp = torch.stack([R[i] for i in parent], -3)
            arm, frame = mv(Rp, pos), mm(Rp, rot)
            P += (Pp + arm).unbind(-2)
            R += mm(frame, axis_mat(axis, torch.stack([q[j] for j in joint], -1))).unbind(-3)
            V += (Vp + torch.linalg.cross(Wp, arm)).unbind(-2)
            W += (Wp + mv(frame, axis) * torch.stack([qd[j] for j in joint], -1).unsqueeze(-1)).unbind(-2)
        return tuple(torch.stack([x[i] for i in out], d) for x, d in ((P, -2), (R, -3), (V, -2), (W, -2)))

    def feet(self, s, links=None):
        """Sole position, rotation and velocity seen from the deck, one row per foot."""
        P, R, V, W = links or self.fk(s, self.feet_plan)
        bR = s.bR.unsqueeze(-3)
        arm = mv(R, self.sole)
        off = P + arm - s.bp.unsqueeze(-2)
        slide = V + torch.linalg.cross(W, arm) - s.bv.unsqueeze(-2) - torch.linalg.cross(s.bw.unsqueeze(-2).expand_as(off), off)
        return tv(bR, off), mm(bR.transpose(-1, -2), R), tv(bR, slide)

    def heights(self, s, steps=False):
        """Lowest point above the ground of the tail, nose and each wheel. Ignores the few mm that a truck can tilt.
        With `steps`, above the stairs underneath each of them."""
        up = s.bR[..., 2, :]
        z = s.bp[..., 2:3]
        points = z[..., None] + (self.kicks * up[..., None, None, :]).sum(-1)
        if steps:
            ahead = s.bR[..., 0, :]
            points = points - height(s.bp[..., 0:1, None] + (self.kicks * ahead[..., None, None, :]).sum(-1), s.bp[..., 1:2, None])
        kicks = points.amin(-1)
        lean = up[..., 1:2].abs().clamp(max=.999)
        reach = torch.sqrt(1 - lean ** 2)
        wheels = z + (self.wheels * up.unsqueeze(-2)).sum(-1) - torch.maximum(.025 * reach + .00725 * lean, .021 * reach + .015 * lean)
        if steps:
            wheels = wheels - height(s.bp[..., 0:1] + (self.wheels * ahead.unsqueeze(-2)).sum(-1), s.bp[..., 1:2])
        return torch.cat((kicks, wheels), -1)

    def over_steps(self, s):
        """Smallest gap to the stairs, counting only the parts of the board that have a step or the platform under them. 1 if none do."""
        high, low = self.heights(s), self.heights(s, True)
        return torch.where(high - low > .01, low, 1.).amin(-1)

    def ahead(self, s):
        """What the learned dynamics must know about the stairs: how many there are, where each edge is, and the height below."""
        x, y = s.bp[..., 0:1], s.bp[..., 1:2]
        there = (y / LANE).round() > torch.arange(MOST, device=x.device)
        edge = torch.tanh((x - RUN * torch.arange(MOST, device=x.device)) / .2)
        return torch.cat((there.float(), there * edge, s.bp[..., 2:] - height(x, y)), -1)

    def read(self, qpos, qvel):
        """Simulator arrays to State. Free-joint angular velocity is stored in body axes."""
        R, bR = quat_mat(qpos[..., self.rq + 3:self.rq + 7]), quat_mat(qpos[..., self.bq + 3:self.bq + 7])
        r, b, a, j = self.rv, self.bv, self.qadr[0], self.vadr[0]
        return State(qpos[..., self.rq:self.rq + 3], R, qvel[..., r:r + 3], mv(R, qvel[..., r + 3:r + 6]),
                     qpos[..., a:a + 29], qvel[..., j:j + 29],
                     qpos[..., self.bq:self.bq + 3], bR, qvel[..., b:b + 3], mv(bR, qvel[..., b + 3:b + 6]),
                     torch.stack([qpos[..., i] for i in self.tq], -1), torch.stack([qvel[..., i] for i in self.tv], -1))

    def arrays(self, s):
        """State back to simulator arrays, with the wheels already turning at the board's speed."""
        n = len(s.p)
        q = torch.tensor(self.start, dtype=torch.float32, device=s.p.device).repeat(n, 1)
        v = torch.zeros(n, self.m.nv, device=s.p.device)
        for a, b, p, R, x, w in ((self.rq, self.rv, s.p, s.R, s.v, s.w), (self.bq, self.bv, s.bp, s.bR, s.bv, s.bw)):
            q[:, a:a + 3], q[:, a + 3:a + 7], v[:, b:b + 3], v[:, b + 3:b + 6] = p, mat_quat(R), x, tv(R, w)
        a, b = self.qadr[0], self.vadr[0]
        q[:, a:a + 29], v[:, b:b + 29], q[:, self.tq], v[:, self.tv] = s.q, s.qd, s.tq, s.tqd
        v[:, self.wheel_v] = (tv(s.bR, s.bv)[:, :1] / self.wheel_r).expand(-1, 4)
        return q, v
