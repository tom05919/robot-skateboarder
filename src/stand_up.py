"""Poses that follow a landing: absorb it, then rise into the riding stance with the feet where they landed."""

import mujoco as mj
import numpy as np

from .ride import START


def matrix(quat):
    out = np.empty(9)
    mj.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def quat(R):
    out = np.empty(4)
    mj.mju_mat2Quat(out, R.ravel())
    return out


def log(R):
    out = np.empty(3)
    mj.mju_quat2Vel(out, quat(R), 1)
    return out


def exp(r):
    out, angle = np.empty(4), np.linalg.norm(r)
    mj.mju_axisAngle2Quat(out, r / max(angle, 1e-9), angle)
    return matrix(out)


def level(R):
    """Only the heading of a rotation."""
    a = np.arctan2(R[1, 0], R[0, 0])
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def fade(t, seconds):
    """From 0 to 1, starting and ending gently."""
    u = min(max(t / seconds, 0), 1)
    return u * u * (3 - 2 * u)


def stand_up(m, plan, frames, speed, dt=.02, rise=1., settle=.2):
    """Fade from `plan`, the poses from the moment both feet are flat, into the riding stance. Returns `frames` poses.

    The plan is real physics, so following it at first keeps the landing's own momentum. Once it runs out, the board rolls on at `speed`."""
    d, calm = mj.MjData(m), np.load(START)["qpos"]
    r, joints = m.joint("g1_floating_base_joint").qposadr[0], m.actuator_trnid[:, 0]
    qa, va, limit = m.jnt_qposadr[joints], m.jnt_dofadr[joints], m.actuator_ctrlrange
    board, feet = m.body("board").id, [m.site("g1_left_foot").id, m.site("g1_right_foot").id]
    trucks = [m.joint(name).qposadr[0] for name in ("rear_pivot", "front_pivot")]
    flat = np.array([1, 1, 0])

    def soles(x):
        d.qpos[:] = x
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        R = d.xmat[board].reshape(3, 3)
        return [((d.site_xpos[f] - d.xpos[board]) @ R, R.T @ d.site_xmat[f].reshape(3, 3)) for f in feet]
    mix = lambda a, b, k: a @ exp(k * log(a.T @ b))
    landed, grip, S = soles(plan[0]), soles(calm)[0][0][2], matrix(calm[r + 3:r + 7])
    there = calm[r:r + 3] - calm[:3] * flat + np.append(np.mean([p[:2] for p, _ in landed], 0), 0)
    out = []
    for i in range(frames):
        q, k, quick = plan[min(i, len(plan) - 1)], fade(i * dt, rise), fade(i * dt, settle)
        x, B = q.copy(), matrix(q[3:7])
        H = level(B)
        deck = mix(B, H, quick)
        x[:3] = q[:3] * flat + H @ [speed * dt * max(i - len(plan) + 1, 0), 0, 0] + [0, 0, (1 - quick) * q[2] + quick * calm[2]]
        x[3:7], x[trucks] = quat(deck), (1 - quick) * q[trucks]
        # The pelvis is measured from the board's position and heading, so it rides along.
        x[r:r + 3] = x[:3] * flat + H @ ((1 - k) * ((q[r:r + 3] - q[:3] * flat) @ H) + k * there)
        x[r + 3:r + 7] = quat(H @ mix(H.T @ matrix(q[r + 3:r + 7]), S, k))
        x[qa] = (1 - k) * q[qa] + k * calm[qa]
        want = [((1 - quick) * p + quick * np.append(p0[:2], grip), mix(R, level(R0), quick)) for (p, R), (p0, R0) in zip(soles(q), landed)]
        for _ in range(30 if i else 0):  # The legs have six motors each, enough to place each sole exactly.
            soles(x)
            for j, (f, (p, R)) in enumerate(zip(feet, want)):
                leg, jp, jr = slice(6 * j, 6 * j + 6), np.empty((3, m.nv)), np.empty((3, m.nv))
                mj.mj_jacSite(m, d, jp, jr, f)
                miss = np.concatenate((d.xpos[board] + deck @ p - d.site_xpos[f], log(deck @ R @ d.site_xmat[f].reshape(3, 3).T)))
                J = np.vstack((jp, jr))[:, va[leg]]
                x[qa[leg]] = np.clip(x[qa[leg]] + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), miss), *limit[leg].T)
        out.append(x)
    return np.array(out)
