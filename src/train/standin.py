"""A crude hand-made ollie in the reference file format. It only exercises the training code.

It does not come from video and nobody has checked that a robot could do it.
"""

import argparse

import mujoco as mj
import numpy as np

from ..g1 import build
from ..ride import START

FPS, RIDE = 50, 1.0
POP, AIR, TAIL_AT = 1.0, .28, np.deg2rad(37)  # Tail strike (s), flight time (s), and deck pitch as the tail lands.
AXLE = np.array([-.198755, -.060])  # Rear axle in the deck's X-Z plane. The deck pitches about it before the pop.


def smooth(t, a, b):
    s = np.clip((t - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def deck(t, ride_z):
    """Height and pitch of the deck. Wheels roll, the nose lifts about the rear axle, then a ballistic hop."""
    if t < POP:
        pitch = TAIL_AT * smooth(t, POP - .10, POP)
    else:
        pitch = TAIL_AT * (1 - smooth(t, POP, POP + .6 * AIR))
    axle_z = ride_z + AXLE[1]
    pivot = lambda a: axle_z - (AXLE[0] * np.sin(a) + AXLE[1] * np.cos(a))
    if t < POP:
        return pivot(pitch), pitch
    if t > POP + AIR:
        return ride_z, 0.
    top, u = pivot(TAIL_AT), t - POP
    launch = (ride_z - top + 4.905 * AIR ** 2) / AIR
    return top + launch * u - 4.905 * u * u, pitch


def make(seconds=2.9, trick=True):
    m = build()
    d = mj.MjData(m)
    start = np.load(START)["qpos"]
    joints = m.actuator_trnid[:, 0]
    qadr, vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    root_v = m.body("g1_pelvis").dofadr[0]
    move = np.concatenate([np.arange(root_v, root_v + 6), vadr])
    d.qpos[:] = start
    mj.mj_forward(m, d)
    board, ride_z = m.body("board").id, start[2]
    sites = [m.site("g1_left_foot").id, m.site("g1_right_foot").id]
    rest = [d.xmat[board].reshape(3, 3).T @ (d.site_xpos[s] - d.xpos[board]) for s in sites]
    turn = [d.site_xmat[s].reshape(3, 3).copy() for s in sites]
    q, rows = start.copy(), []
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    for i in range(int(round(seconds * FPS)) + 1):
        t = i / FPS
        z, pitch = deck(t, ride_z) if trick else (ride_z, 0.)
        up = float(trick)
        lift = up * (.16 * smooth(t, POP - .06, POP + .4 * AIR) - .16 * smooth(t, POP + .4 * AIR, POP + AIR)
                     - .07 * smooth(t, .3, POP - .15) + .07 * smooth(t, POP - .12, POP)
                     - .06 * smooth(t, POP + .8 * AIR, POP + AIR + .06) + .06 * smooth(t, POP + AIR + .1, POP + AIR + .5))
        tuck = up * .03 * (smooth(t, POP + .02, POP + .08) - smooth(t, POP + .5 * AIR, POP + .6 * AIR))
        front = up * .03 * (smooth(t, POP - .06, POP) - smooth(t, POP + .02, POP + .08)) + tuck
        c, s = np.cos(pitch), np.sin(pitch)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        q[:3], q[3:7] = [start[0], start[1], z], [np.cos(pitch / 2), 0, -np.sin(pitch / 2), 0]
        for _ in range(30 if i == 0 else 12):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            J, e = [], []
            for site, place, face, gap in zip(sites, rest, turn, (front, tuck)):
                mj.mj_jacSite(m, d, jp, jr, site)
                want = R @ face
                error = np.empty(3)
                quat = np.empty(4)
                mj.mju_mat2Quat(quat, (want @ d.site_xmat[site].reshape(3, 3).T).ravel())
                mj.mju_quat2Vel(error, quat, 1)
                J += [100 * jp, 15 * jr]
                e += [100 * (q[:3] + R @ (place + [0, 0, gap]) - d.site_xpos[site]), 15 * error]
            mj.mj_jacBody(m, d, jp, jr, m.body("g1_pelvis").id)
            J.append(30 * jp)
            e.append(30 * (start[13:16] + [0, 0, lift] - d.xpos[m.body("g1_pelvis").id]))
            error = np.empty(3)
            back = np.empty(4)
            mj.mju_negQuat(back, d.xquat[m.body("g1_pelvis").id])
            mj.mju_mulQuat(quat, start[16:20], back)
            mj.mju_quat2Vel(error, quat, 1)
            J.append(15 * jr); e.append(15 * error)
            J.append(np.eye(m.nv)[vadr]); e.append(start[qadr] - q[qadr])
            A, b = np.vstack(J)[:, move], np.concatenate(e)
            step = np.zeros(m.nv)
            step[move] = np.linalg.solve(A.T @ A + 1e-4 * np.eye(len(move)), A.T @ b)
            mj.mj_integratePos(m, q, step, .7)
            q[qadr] = np.clip(q[qadr], *m.jnt_range[joints].T)
        shift = np.array([RIDE * t, 0, 0])
        rows.append((q[13:16] + shift, q[16:20].copy(), q[qadr].copy(), q[:3] + shift, q[3:7].copy()))
    t = np.arange(len(rows)) / FPS
    air = up * ((t > POP + 1e-6) & (t < POP + AIR - 1e-6)) > 0
    catch = POP + .6 * AIR
    out = dict(zip(("root_pos", "root_quat", "joint_pos", "board_pos", "board_quat"), map(np.array, zip(*rows))))
    return dict(out, fps=float(FPS), joint_names=np.array([m.actuator(i).name.removeprefix("g1_") for i in range(m.nu)]),
                front_on=~(up * ((t > POP - .05) & (t < catch)) > 0), rear_on=~(up * ((t > POP + .01) & (t < catch)) > 0),
                tail_down=up * (abs(t - POP) < .011) > 0, wheels_down=~air, foot_weight=np.ones((len(t), 2)),
                t_pop=POP, t_catch=catch, t_land=POP + AIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--ride", action="store_true", help="only stand and roll, with no trick")
    parser.add_argument("--seconds", type=float, default=2.9)
    args = parser.parse_args()
    np.savez(args.out, **make(args.seconds, not args.ride))
