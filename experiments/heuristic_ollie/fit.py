"""Rebuild gains for the selected hand-designed and search-tuned joint commands."""

from pathlib import Path
import argparse

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np

from src.g1 import build
from src.ride import SUBSTEPS
from .evaluate import CHECKPOINT, HERE
from .policy import PHASES

# Supported crouch. The servos need offsets to bear weight even when stationary.
REST = np.array([-.521, .255, .313, 1., -.338, -.107, -.542, -.097, -.196, 1., -.4, -.126,
                 0, 0, -.105, -.109, .706, .046, .83, 0, -.014, .005, -.109, -.706, -.046, .83, 0, -.014, -.005])


def sensors(d, pelvis):
    r = d.xmat[pelvis]
    return np.r_[r[7], -r[6], d.qpos[20:], d.qvel[15:]]


def balance(m, d, pelvis):
    """Solve a local quadratic regulator, keeping only columns available from the robot."""
    d.ctrl[:] = REST
    mj.mj_step(m, d, nstep=12 * SUBSTEPS)
    n = m.nv
    A, B = np.empty((2*n, 2*n)), np.empty((2*n, m.nu))
    mj.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
    a, b = np.eye(2*n), np.zeros_like(B)
    for _ in range(SUBSTEPS):
        a, b = A @ a, A @ b + B
    q = np.zeros(2*n)
    q[15:17], q[18:33] = 15, 1
    q[n+15:n+18], q[n+18:] = .1, .006
    Q, R = np.diag(q), np.diag([1.] * 12 + [4.] * 17)
    P = Q.copy()
    for _ in range(300):
        K = np.linalg.solve(R + b.T @ P @ b, b.T @ P @ a)
        P = Q + .999 * a.T @ P @ (a - b @ K)
        P = (P + P.T) / 2
    center = sensors(d, pelvis)
    center[31:] = 0.
    return K[:, np.r_[15:17, 18:n, n+15:2*n]], center


def prepare(m):
    # Offline feature extraction below uses the G1 and deck free joints in this order.
    pelvis = m.body("g1_pelvis").id
    assert m.nq == 49 and m.nv == 47 and m.body_dofadr[pelvis] == 12
    np.testing.assert_array_equal(m.jnt_qposadr[m.actuator_trnid[:, 0]], np.arange(20, 49))
    with np.load(HERE / "start.npz") as z:
        q, v = z["q"], z["v"]
    with np.load(CHECKPOINT) as z:
        starts = [(q, v), *zip(z["starts_q"][:32], z["starts_v"][:32])]
    d = mj.MjData(m)
    d.qpos[:], d.qvel[:] = q, v
    mj.mj_forward(m, d)
    K, center = balance(m, d, pelvis)
    rolling = []
    for i, (q, v) in enumerate(starts):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q, v
        mj.mj_forward(m, d)
        for _ in range(50 + int(43 * np.random.default_rng(i).random())):
            d.ctrl[:] = REST - K @ (sensors(d, pelvis) - center)
            mj.mj_step(m, d, nstep=SUBSTEPS)
        rolling.append(np.r_[0., d.qpos, d.qvel])
    return K, center, np.array(rolling)


def features(states):
    """One set for the controller and a richer set for measuring errors offline."""
    p, v = states[:, 1:50], states[:, 50:]
    w, x, y, z = p[:, 16:20].T
    tilt = np.c_[2*(y*z + w*x), 2*(w*y - x*z)]
    seen = np.c_[tilt, p[:, 20:35], v[:, 15:33]*.04]
    deck = p[:, 3:7]
    heading = 2*np.arctan2(deck[:, 3], deck[:, 0])
    facing = 2*np.arctan2(z, w) + np.pi/2
    c, s = np.cos(heading), np.sin(heading)
    dx, dy, dz = (p[:, 13:16] - p[:, :3]).T
    vx, vy, vz = (v[:, 12:15] - v[:, :3]).T
    full = np.c_[seen, (dx*c + dy*s)*4, (dy*c - dx*s)*7, dz*4, vx*.25, vy*.36, vz*.10,
                 (facing-heading)*1.2, p[:, 2]*5, deck[:, 1]*3, deck[:, 2]*3,
                 v[:, 2]*.23, v[:, 3:6]*.07, v[:, 12:15]*.09]
    return seen, full


def fit(m, starts, commands, pool):
    workers = [mj.MjData(m) for _ in range(6)]

    def advance(states, u):
        result, _ = pool.rollout(m, workers, states, np.repeat(u, SUBSTEPS, axis=1), chunk_size=3)
        return result[:, -1].copy()

    rng = np.random.default_rng(3)
    batch = rng.integers(len(starts), size=193)
    batch[0] = 0  # Keep one unperturbed simulation as the target.
    states = starts[batch]
    centers, gains = [], []
    for t, end in zip(PHASES, (*PHASES[1:], len(commands))):
        seen, full = features(states)
        centers.append(seen[0])
        noise = rng.normal(size=(len(states), 12)) * (.022 if t < 21 else .045)
        noise[0] = 0
        u = np.tile(commands[t:end], (len(states), 1, 1))
        u[:, :, :12] += noise[:, None, :]
        future = advance(states, u)
        y = features(future)[1]
        if end < len(commands):
            extra = np.tile(commands[end:end+1], (len(states), 1, 1))
            y = np.c_[y, features(advance(future, extra))[1]]
        y -= y[0].copy()

        # Estimate how each leg command affects the next state. Use only what
        # the sensors can predict to cancel that error, with limited effort.
        x = np.c_[full - full[0], noise]
        effect = np.linalg.solve(x.T @ x + .0003*np.eye(x.shape[1]), x.T @ y)[-12:]
        e = np.clip(seen - seen[0], -.15, .15)
        drift = np.linalg.solve(e.T @ e + .002*np.eye(e.shape[1]), e.T @ (y - noise @ effect))
        gain = drift @ effect.T @ np.linalg.inv(effect @ effect.T + .08*np.eye(12))
        gains.append(gain)
        u[:, :, :12] += (np.clip(-e @ gain, -.15, .15) - noise)[:, None, :]
        states = advance(states, u)
    return np.array(centers), np.array(gains)


def rebuild(path):
    m = build()
    K, center, starts = prepare(m)
    poses = np.loadtxt(HERE / "targets.csv", delimiter=",")
    commands = np.tile(REST, (len(poses), 1))
    commands[:, [*range(12), 13, 14, 16]] = poses
    commands[:, 23] = -commands[:, 16]
    with Rollout(nthread=6) as pool:
        offset, gain = fit(m, starts, commands, pool)

    def angle(x):
        return (x * 10000).round().astype("int16")

    scale = np.abs(gain).max(axis=(1, 2), keepdims=True) / 127
    K[:, 31:] *= 6
    factor = np.abs(K).max(axis=1, keepdims=True) / 127
    np.savez_compressed(path, poses=angle(poses), ride=angle(REST), center=angle(center[:31]),
                        offset=angle(offset), jump=(gain/scale).round().astype("int8"), units=scale.astype("float16"),
                        steady=(K/factor).round().astype("int8"), factor=factor.astype("float16"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    rebuild(parser.parse_args().out)
