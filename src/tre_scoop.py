"""Unscored scoop diagnostics. Both runs leave the board entirely to MuJoCo."""
import numpy as np
import mujoco as mj

from .board import WHEELS
from .g1 import build


def probe(r, hz, prescribed):
    """Compare torque-limited joint tracking with an imposed rider path."""
    m = build(hz)
    d = mj.MjData(m)
    pelvis = m.body("g1_pelvis")
    root = m.jnt_qposadr[pelvis.jntadr[0]]
    v0 = pelvis.dofadr[0]
    adr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    fps = int(r["fps"])
    first = round((float(r["t_pop"]) - .16) * fps)
    last = round((float(r["t_front_catch"]) - first / fps) * hz)
    # Start rolling, both feet on, before the press. No midair initialization.
    q = r["joint_pos"]
    poses = np.tile(m.qpos0, (len(q), 1))
    poses[:, root:root+3], poses[:, root+3:root+7], poses[:, adr] = r["root_pos"], r["root_quat"], q
    d.qpos[:] = poses[first]
    d.qpos[:7] = r["support_pose"][first]
    mj.mj_differentiatePos(m, d.qvel, 2/fps, poses[first-1], poses[first+1])
    d.joint("deck").qvel[0] = r["speed"]
    for w in WHEELS:
        d.joint(w).qvel[0] = r["speed"] / m.geom(w).size[0]

    # Account for the position actuators' velocity damping. No learned policy.
    kd_over_kp = -m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0]
    ctrl = q + np.gradient(q, 1/fps, axis=0) * kd_over_kp
    strike = None
    pair = {m.geom("ground").id, m.geom("tail").id}
    rot = []
    velocity = np.empty(m.nv)
    for step in range(last + 1):
        frame = first + step * fps / hz
        j = int(frame)
        f = frame - j
        d.ctrl[:] = (1-f) * ctrl[j] + f * ctrl[j+1]
        if prescribed:
            # Diagnostic only. Enforce just the robot pose and velocity each
            # tick to separate path geometry from motor tracking errors.
            d.qpos[root:] = poses[j, root:] + f * (poses[j+1, root:] - poses[j, root:])
            mj.mju_normalize4(d.qpos[root+3:root+7])
            mj.mj_differentiatePos(m, velocity, 1/fps, poses[j], poses[j+1])
            d.qvel[v0:] = velocity[v0:]
        mj.mj_step(m, d)
        if strike is None and any(set(c.geom) == pair for c in d.contact):
            strike = frame / fps - float(r["t_pop"])
        rot.append(d.body("board").xmat.copy().reshape(3, 3))
    R = np.array(rot)
    # ZYX yaw and roll are unambiguous here only while the nose stays away from vertical.
    if np.max(np.abs(R[:, 2, 0])) > .99:
        raise ValueError("Deck nearly vertical, cannot separate yaw and roll reliably")
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    roll = np.unwrap(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    return strike, np.degrees(yaw[-1] - yaw[0]), np.degrees(roll[-1] - roll[0])


if __name__ == "__main__":
    ref = dict(np.load("assets/tre.npz"))
    for rate in (1600, 3200):
        for imposed in (False, True):
            hit, spin, flip = probe(ref, rate, imposed)
            label = "prescribed rider" if imposed else "motor targets"
            event = "no tail strike" if hit is None else f"strike {1000*hit:+.0f} ms"
            print(f"{rate} Hz  {label:17s}  {event:16s}  yaw {spin:+.1f} deg  roll {flip:+.1f} deg at planned front catch")
