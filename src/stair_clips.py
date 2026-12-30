"""Turn a flatground target motion into the same trick down one, two or three stairs.

  python -m src.stair_clips runs/m3/ref/cue.npz runs/m5/ref/tre_wait.npz --out runs/m6/ref

Everything up to the flat landing is unchanged, except for a faster roll-in. From the top of the flight the board falls as gravity says, so
the drop adds time in the air. The feet catch the board there, the legs reach for the ground, absorb the landing, and stand up.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from .board import WHEELS
from .g1 import build
from .ride import START
from .stairs import LANE, MOST, RISE, RUN
from .stand_up import exp, fade, level, log, matrix, quat

G, FPS = 9.81, 50
# Roll-in speed in m/s. The tail strike costs about 0.5 m/s, so at 1.9, 2.3 and 2.7 the board came down on the last step. Tested on 2026-12-30.
SPEED = {1: 2.3, 2: 2.8, 3: 3.5}
POP_AT = -.06                     # Where the middle of the board is at the pop. The platform ends at 0, and the rear wheels are 20 cm behind the middle.
LEAD = 180                        # Most frames of rolling and crouching kept before the pop, so that waiting for the cue is practised too.
REACH = .64                       # Pelvis height over the board at touchdown. In free fall the feet can push the board away but never pull it back.
LOW = {1: .48, 2: .46, 3: .44}    # Pelvis height over the board at the bottom of the landing.


def poses(raw, m):
    """The clip as MuJoCo positions, whichever way it was stored."""
    if "qpos" in raw:
        return np.array(raw["qpos"], float)
    q = np.zeros((len(raw["root_pos"]), m.nq))
    root = m.joint("g1_floating_base_joint").qposadr[0]
    q[:, :3], q[:, 3:7], q[:, root:root + 3], q[:, root + 3:root + 7] = raw["board_pos"], raw["board_quat"], raw["root_pos"], raw["root_quat"]
    q[:, m.jnt_qposadr[m.actuator_trnid[:, 0]]] = raw["joint_pos"]
    return q


class Legs:
    """Place both soles exactly where they should be on the deck, with the pelvis fixed."""

    def __init__(self, m):
        self.m, self.d, self.board = m, mj.MjData(m), m.body("board").id
        self.feet = [m.site("g1_left_foot").id, m.site("g1_right_foot").id]
        joints = m.actuator_trnid[:, 0]
        self.qa, self.va = m.jnt_qposadr[joints], m.jnt_dofadr[joints]

    def soles(self, q):
        m, d = self.m, self.d
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        R = d.xmat[self.board].reshape(3, 3)
        return [((d.site_xpos[f] - d.xpos[self.board]) @ R, R.T @ d.site_xmat[f].reshape(3, 3)) for f in self.feet]

    def solve(self, q, want, rounds=40):
        m, d, limit = self.m, self.d, self.m.actuator_ctrlrange
        for _ in range(rounds):
            self.soles(q)
            B = d.xmat[self.board].reshape(3, 3)
            for i, (f, (p, R)) in enumerate(zip(self.feet, want)):
                leg, jp, jr = slice(6 * i, 6 * i + 6), np.empty((3, m.nv)), np.empty((3, m.nv))
                mj.mj_jacSite(m, d, jp, jr, f)
                miss = np.concatenate((d.xpos[self.board] + B @ p - d.site_xpos[f], log(B @ R @ d.site_xmat[f].reshape(3, 3).T)))
                J = np.vstack((jp, jr))[:, self.va[leg]]
                q[self.qa[leg]] = np.clip(q[self.qa[leg]] + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), miss), *limit[leg].T)
        return q


def down(raw, n, m=None):
    """The clip for `n` stairs, in the lane where those stairs are."""
    m = m or build()
    raw = {k: np.array(raw[k]) for k in raw}
    pop = int(np.ceil(float(raw["t_pop"]) * FPS))
    first = max(pop - LEAD, 0)
    q = poses(raw, m)[first:]
    P, L = pop - first, int(np.ceil(float(raw["t_land"]) * FPS)) - first
    legs, calm, dt = Legs(m), np.load(START)["qpos"], 1 / FPS
    root, flat, drop = m.joint("g1_floating_base_joint").qposadr[0], np.array([1, 1, 0]), n * RISE
    extra, ride, trucks = SPEED[n] - float(raw["speed"]), calm[2], [m.joint(k).qposadr[0] for k in ("rear_pivot", "front_pivot")]
    top = P + int(q[P:L, 2].argmax())
    fall = int(round(np.sqrt(2 * (q[top, 2] - ride + drop) / G) * FPS))  # Frames from the top of the flight to the landing below.
    hang = fall - (L - top)                                              # Of those, the ones the flat trick did not have.
    assert hang > 0
    down_at = L + hang
    planted = legs.soles(q[-1])  # Where the feet end up, and the first frame where both are there.
    settled = next(i for i in range(L, len(q)) if all(np.linalg.norm(p - p1) < .015 for (p, _), (p1, _) in zip(legs.soles(q[i]), planted)))

    def seen(i):
        """The pelvis from the board's position and heading."""
        H = level(matrix(q[i, 3:7]))
        return (q[i, root:root + 3] - q[i, :3]) @ H, H.T @ matrix(q[i, root + 3:root + 7])
    at, air = q[L].copy(), legs.soles(q[L])
    reach = max(seen(L)[0][2], REACH)
    sink = G * fall * dt
    stroke = reach - LOW[n]
    stop = 2 * stroke / sink  # Seconds to bring the body to rest over that distance.
    out = []
    total = down_at + (len(q) - L)
    for i in range(total):
        t = i * dt
        x = q[i].copy() if i <= L else at.copy()
        if i > top:
            z = q[top, 2] - .5 * G * ((i - top) * dt) ** 2
            x[root + 2] += z - x[2] if i <= L else 0
            x[2] = z
        if i > L:
            late = min(i - down_at, len(q) - 1 - L)  # Frames since the landing below.
            part = fade((i - L) * dt, hang * dt)
            src = q[L + max(late, 0)]
            H, k = level(matrix(src[3:7])), fade((i - L) * dt, max(hang * dt, .06))
            B = matrix(at[3:7])
            deck = (B @ exp(k * log(B.T @ level(B)))) if late < 0 else H
            x[:2] = at[:2] + [float(raw["speed"]) * dt * min(i - L, hang), 0] + (src[:2] - at[:2] if late > 0 else 0)
            x[2] = max(z, ride - drop) if late < 0 else ride - drop
            x[3:7], x[trucks] = quat(deck), 0
            place, turned = seen(L + max(late, 0))
            goal = seen(settled)[0]
            side = place[:2] if late > settled - L else (1 - part) * seen(L)[0][:2] + part * goal[:2]
            if late < 0:
                even = (i - L) / hang  # At a steady speed, because nothing can slow it down again in the air.
                high = (1 - even) * seen(L)[0][2] + even * reach
            else:
                s = min(late * dt, stop)
                high = reach - sink * s + sink * s * s / (2 * stop)
                k = fade(late * dt - stop, 1.)
                high = (1 - k) * high + k * (calm[root + 2] - calm[2])
            x[root:root + 3] = x[:3] + level(matrix(x[3:7])) @ np.append(side, high)
            x[root + 3:root + 7] = quat(level(matrix(x[3:7])) @ turned)
            x[legs.qa] = src[legs.qa]
            want = [((1 - part) * p + part * p1, R @ exp(part * log(R.T @ R1))) for (p, R), (p1, R1) in zip(air, planted)]
            x = legs.solve(x, want)
        x[[0, root]] += extra * t
        x[[2, root + 2]] += drop
        out.append(x)
    out = np.array(out)
    shift = POP_AT - out[P, 0]
    out[:, [0, root]] += shift
    out[:, [1, root + 1]] += n * LANE - np.median(out[:P, 1])
    grow = lambda x, fill: np.concatenate((x[first:first + L + 1], fill(L + 1, down_at), x[first + L:]))
    hold = lambda value: (lambda a, b: np.full(b - a, value))
    on = {"front_on": grow(raw["front_on"].astype(bool), hold(True)), "rear_on": grow(raw["rear_on"].astype(bool), hold(True)),
          "tail_down": grow(raw["tail_down"].astype(bool), hold(False)), "wheels_down": grow(raw["wheels_down"].astype(bool), hold(False))}
    on["wheels_down"][top:down_at], on["wheels_down"][down_at:] = False, True
    on["rear_on"][L:L + (hang + 1) // 2] = False if not raw["rear_on"][first + L] else True
    on["front_on"][down_at:] = on["rear_on"][down_at:] = True  # The flat plan lets the feet hop just after it lands. A fall like this needs both legs.
    weight = np.concatenate((raw["foot_weight"][first:first + L + 1], np.ones((total - L - 1, 2))))
    known = {}
    if "qvel" in raw:  # Exact speeds and commands hold until the flat landing.
        v, u = np.full((total, m.nv), np.nan), np.full((total, m.nu), np.nan)
        v[:L], u[:L - 1] = raw["qvel"][first:first + L], raw["target"][first:first + L - 1]
        v[:, [0, m.joint("g1_floating_base_joint").dofadr[0]]] += extra
        for w in WHEELS:
            v[:, m.joint(w).dofadr[0]] += extra / m.geom(w).size[0]
        v[top:L, [2]] = np.nan  # The fall is gravity's here, not the flat plan's.
        v[np.isnan(v).any(1)] = np.nan
        known = {"qvel": v, "target": u}
    return dict(fps=FPS, root_pos=out[:, root:root + 3], root_quat=out[:, root + 3:root + 7], joint_pos=out[:, legs.qa], joint_names=raw["joint_names"],
                board_pos=out[:, :3], board_quat=out[:, 3:7], foot_weight=weight, speed=SPEED[n], extra=extra, stairs=n, qpos=out,
                t_pop=float(raw["t_pop"]) - first / FPS, t_catch=float(raw["t_catch"]) - first / FPS, t_land=down_at / FPS,
                trick=str(raw["trick"]) if "trick" in raw else "ollie", **known, **on)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = build()
    for path in a.clips:
        for n in range(1, MOST + 1):
            c = down(np.load(path), n, model)
            name = f"{c['trick'].replace(' ', '_')}_{n}.npz"
            np.savez(a.out / name, **c)
            land = int(round(c["t_land"] * FPS))
            print(f"{name}: rolls in at {SPEED[n]} m/s, {c['t_land'] - c['t_pop']:.2f} s in the air, lands {c['board_pos'][land, 0] - (n - 1) * RUN:.2f} m past the last step, "
                  f"sinking at {(c['board_pos'][land - 2, 2] - c['board_pos'][land - 1, 2]) * FPS:.1f} m/s")
