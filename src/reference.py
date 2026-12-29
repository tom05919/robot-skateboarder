"""M3. Turn the combined human ollie into a G1 and board reference at 50 Hz."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from .g1 import build

AXLE_X, AXLE_Z, KICK_X = .198755, .060, .238   # Board geometry from assets/board.xml, in metres.
HUMAN_POP, HUMAN_AIR = 0.0, .45                # Seconds in the human clip, measured from the wheels.
DECK_SCALE = 2 * AXLE_X / .44                  # Our wheelbase over his.
REAR_X, FRONT_X = -.285, .09                   # Ollie stance. Back foot flat on the tail, front foot behind the bolts.


def ease(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def deck_surface(x):
    """Height and slope of the grip where a foot rests, in the board frame."""
    if x < -KICK_X:
        return .0052 + (-KICK_X - x) * np.tan(np.radians(17)), np.radians(17)
    if x > KICK_X:
        return .0052 + (x - KICK_X) * np.tan(np.radians(19)), -np.radians(19)
    return .0125, 0.0  # The foot bridges the raised edges of the concave.


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def strike_angle(m):
    """Deck angle at which the tail touches while the rear wheels are still down."""
    d, ground, tail = mj.MjData(m), m.geom("ground").id, m.geom("tail").id
    for a in np.radians(np.arange(15, 60, .1)):
        pos, R = board_pose(0, 0, a)
        d.qpos[:3], d.qpos[3:7] = pos, quat(R)
        mj.mj_kinematics(m, d)
        if mj.mj_geomDistance(m, d, ground, tail, 1., None) <= 0:
            return a
    raise RuntimeError("The tail never touches.")


def board_pose(rear_x, rear_lift, pitch, radius=.025):
    R = rot_y(-pitch)
    return np.array([rear_x, 0, radius + rear_lift]) + R @ [AXLE_X, 0, AXLE_Z], R


def quat(R):
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.asarray(R).ravel())
    return q


def plan(h, m, air, height, speed, slide, lead=.75, tail=1.45):
    """Everything the robot should do, on a 5 ms clock, before solving for joints."""
    dt = .005
    prep = -h["time"][0]                      # Human crouch and extension, kept at real speed.
    t = np.arange(0, lead + prep + air + tail, dt)
    pop, land = lead + prep, lead + prep + air
    # Robot time to human time. Only the flight is shortened, because a lower jump is a shorter one.
    s = np.where(t < pop, np.maximum(t - pop, h["time"][0]),
                 np.where(t < land, (t - pop) / air * HUMAN_AIR, np.minimum(HUMAN_AIR + t - land, h["time"][-1])))
    get = lambda k: np.stack([np.interp(s, h["time"], c) for c in h[k].reshape(len(h["time"]), -1).T], 1)
    touch = strike_angle(m)
    pitch = np.radians(get("pitch")[:, 0])
    human = np.radians(np.interp(0, h["time"], h["pitch"][:, 0]))
    pitch = np.where(pitch > human, touch + .5 * (pitch - human), pitch * touch / human)
    pitch = pitch * (1 - ease(t, land - .05, land - .005)) * (t > pop - .12)  # All four wheels land together.
    lift = np.clip(get("rear")[:, 0], 0, None) / h["rear"].max() * height * ((t > pop) & (t < land))
    x = speed * t
    boards = [board_pose(a, b, c) for a, b, c in zip(x, lift, pitch)]
    return dict(t=t, s=s, pop=pop, land=land, pitch=pitch, lift=lift, get=get, boards=boards, touch=touch,
                settle=ease(t, land + .45, land + .95), sink=ease(t, lead - .55, lead - .05), slide=slide)


def ollie_feet(p, J, u, raise_foot):
    t, get, n = p["t"], p["get"], len(J)
    midF = DECK_SCALE * (get("Ftoe")[:, 0] + get("Fheel")[:, 0]) / 2
    start = midF[np.searchsorted(t, p["pop"] - .15)]
    front = FRONT_X + p["slide"] * (midF - start) * (t > p["pop"] - .15)
    front = np.where(u >= 1, np.interp(p["land"], t, front), front)
    yawF = np.arctan2(J[:, 10, 0] - J[:, 7, 0], -(J[:, 10, 1] - J[:, 7, 1]))
    yawR = np.arctan2(J[:, 11, 0] - J[:, 8, 0], -(J[:, 11, 1] - J[:, 8, 1]))
    clear = .02 * np.sin(np.pi * np.clip(u / .5, 0, 1))  # The back foot unloads briefly after the pop.
    targets = []
    for i in range(n):
        pos, R = p["boards"][i]
        out = []
        for fx, yaw, gap in ((front[i], .5 * yawF[i], 0.), (REAR_X, .3 * yawR[i], clear[i])):
            z, slope = deck_surface(fx)
            Rf = R @ rot_y(slope) @ rot_z(np.clip(yaw, -.35, .35) - np.pi / 2)
            out.append((pos + R @ [fx, 0, z + .002 + gap + raise_foot[len(out)][i]], Rf))
        targets.append(out)
    return front, targets


def solve(h, m, p, raise_foot):
    """Inverse kinematics, one 5 ms step at a time. Feet first, then balance, then style."""
    t, s, get, n = p["t"], p["s"], p["get"], len(p["t"])
    d = mj.MjData(m)
    root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
    joints = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
    adr, dof = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    v0 = m.body("g1_pelvis").dofadr[0]
    move = np.concatenate([np.arange(v0, v0 + 6), dof])
    names = [m.actuator(i).name for i in range(m.nu)]
    hipz = -(m.body("g1_left_hip_pitch_link").pos[2])
    d.qpos[root + 3] = 1
    mj.mj_forward(m, d)
    leg = sum(np.linalg.norm(d.body(a).xpos - d.body(b).xpos) for a, b in (
        ("g1_left_hip_roll_link", "g1_left_knee_link"), ("g1_left_knee_link", "g1_left_ankle_pitch_link")))
    ankle = d.body("g1_left_ankle_pitch_link").xpos[2] - d.site("g1_left_foot").xpos[2]
    J = np.stack([np.interp(s, h["time"], c) for c in h["joints"].reshape(len(h["time"]), -1).T], 1).reshape(n, 22, 3)
    pick = np.abs(s[:, None] - h["time"][None]).argmin(1)
    toG1 = lambda R: np.stack([R[..., 2], R[..., 0], R[..., 1]], -1)  # SMPL axes to x forward, y left, z up.
    pelvisR, chestR = toG1(h["rot"][pick, 0]), toG1(h["rot"][pick, 9])
    k = leg / p.get("human_leg", .845)
    hip, ankR, ankF = get("hip"), get("ankR"), get("ankF")
    low = np.minimum(ankR[:, 1], ankF[:, 1])
    stretch = np.minimum(k * (hip[:, 1] - low), .965 * leg)
    ride = .86 * leg                                   # Hip height when simply riding.
    stretch = (1 - p["sink"]) * ride + p["sink"] * stretch
    stretch = (1 - p["settle"]) * stretch + p["settle"] * ride
    # Where each foot goes, in the board frame.
    u = np.clip((t - p["pop"]) / (p["land"] - p["pop"]), 0, 1)
    if "foot_targets" in p:
        front, targets = p["foot_targets"](J, raise_foot)
    else:
        front, targets = ollie_feet(p, J, u, raise_foot)
    footz = np.array([min(a[0][2], b[0][2]) for a, b in targets]) + ankle
    pz = footz + stretch + hipz
    a, b = np.searchsorted(t, p["pop"]), np.searchsorted(t, p["land"])
    air = t[b] - t[a]
    v_up = (pz[b] - pz[a] + .5 * 9.81 * air ** 2) / air   # In the air only gravity sets the height.
    pz[a:b] = pz[a] + v_up * (t[a:b] - t[a]) - .5 * 9.81 * (t[a:b] - t[a]) ** 2
    # Accelerate smoothly out of the crouch so the hips are already moving at takeoff speed when the tail hits.
    c = np.searchsorted(t, p["pop"] - p.get("rise", .34))
    T, f = t[a] - t[c], (t[c:a] - t[c]) / (t[a] - t[c])
    pz[c:a] = ((2 * f**3 - 3 * f**2 + 1) * pz[c] + (3 * f**2 - 2 * f**3) * pz[a] + (f**3 - f**2) * T * v_up)
    w = np.exp(-.5 * (np.arange(-8, 9) / 3.) ** 2)
    blur = lambda v: np.convolve(np.pad(v, 8, "edge"), w / w.sum(), "valid")
    pz = np.where((abs(t - t[c]) < .04) | (abs(t - t[b]) < .03), blur(pz), pz)
    shift = .8 * DECK_SCALE * hip[:, 0]
    calm = (REAR_X + FRONT_X) / 2
    shift = (1 - p["sink"]) * calm + p["sink"] * np.clip(shift - .02, -.20, -.04)
    done = (REAR_X + front[-1]) / 2
    shift = (1 - p["settle"]) * shift + p["settle"] * done
    px = np.array([q[0][0] for q in p["boards"]]) + blur(shift)
    style = np.clip(p["sink"] * (1 - p["settle"]), 0, 1)
    # The ollie skater drops his hands past his thighs. CJ keeps counterbalancing at the catch.
    arms = style * p.get("arm_weight", 1 - .92 * ease(t, p["land"] - .16, p["land"] + .02))
    upright = rot_z(-np.pi / 2)
    rest = np.zeros(m.nu)
    for i, name in enumerate(names):
        rest[i] = {"knee": .7, "hip_pitch": -.4, "ankle_pitch": -.35, "elbow": .9}.get(name[3:].split("_", 1)[1].replace("_joint", ""), 0)
        if "shoulder_roll" in name:
            rest[i] = .5 if "left" in name else -.5
    arm = np.array([bool({"shoulder", "elbow", "wrist"} & set(x.split("_"))) for x in names])
    jp, jr, e, tq = np.empty((3, m.nv)), np.empty((3, m.nv)), np.empty(3), np.empty(4)

    def turn(want, have):
        q = quat(want @ have.reshape(3, 3).T)
        mj.mju_quat2Vel(e, q, 1)
        return e.copy()

    def blend(R, amount):
        mj.mju_quat2Vel(e, quat(R @ upright.T), 1)
        mj.mju_axisAngle2Quat(tq, e / (np.linalg.norm(e) + 1e-9), amount * np.linalg.norm(e))
        out = np.empty(9)
        mj.mju_quat2Mat(out, tq)
        return out.reshape(3, 3) @ upright

    limbs = [("g1_left_shoulder_pitch_link", "g1_left_elbow_link", 16, 18), ("g1_left_elbow_link", "g1_left_wrist_yaw_link", 18, 20),
             ("g1_right_shoulder_pitch_link", "g1_right_elbow_link", 17, 19), ("g1_right_elbow_link", "g1_right_wrist_yaw_link", 19, 21)]
    knees = [("g1_left_hip_roll_link", "g1_left_knee_link", 1, 4), ("g1_right_hip_roll_link", "g1_right_knee_link", 2, 5)]
    d.qpos[root:root + 3], d.qpos[root + 3:root + 7], d.qpos[adr] = [px[0], 0, pz[0]], quat(upright), rest
    Q, errors = [], []
    for i in range(n):
        d.qpos[:3], d.qpos[3:7] = p["boards"][i][0], quat(p["boards"][i][1])
        flying = t[a] < t[i] < t[b]
        last = d.qpos[adr].copy()
        for it in range(40 if i == 0 else 6):
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            rows, want = [], []
            for (pos, R), name in zip(targets[i], ("g1_left_foot", "g1_right_foot")):
                site = d.site(name)
                mj.mj_jacSite(m, d, jp, jr, site.id)
                rows += [120 * jp, (12 if flying else 25) * jr]
                want += [120 * (pos - site.xpos), (12 if flying else 25) * turn(R, site.xmat)]
            body = d.body("g1_pelvis")
            mj.mj_jacBody(m, d, jp, jr, body.id)
            rows += [40 * jp[[0, 2]], 6 * jr]
            want += [40 * (np.array([px[i], pz[i]]) - body.xpos[[0, 2]]), 6 * turn(blend(pelvisR[i], .6 * style[i]), body.xmat)]
            mj.mj_jacSubtreeCom(m, d, jp, body.id)
            rows.append(40 * jp[1:2]); want.append([40 * -d.subtree_com[body.id][1]])
            chest = d.body("g1_torso_link")
            mj.mj_jacBody(m, d, None, jr, chest.id)
            rows.append(4 * jr); want.append(4 * turn(blend(chestR[i], .7 * style[i]), chest.xmat))
            for group, weight in ((limbs, 3. * arms[i]), (knees, 2. * style[i])):
                for a0, b0, ja, jb in group:
                    A, B = d.body(a0), d.body(b0)
                    mj.mj_jacBody(m, d, jp, None, B.id); JB = jp.copy()
                    mj.mj_jacBody(m, d, jp, None, A.id)
                    gap, aim = B.xpos - A.xpos, J[i, jb] - J[i, ja]
                    rows.append(weight * (JB - jp)); want.append(weight * (aim / np.linalg.norm(aim) * np.linalg.norm(gap) - gap))
            eye = np.eye(m.nv)[dof]
            loose = np.where(arm, .15 + .8 * (1 - arms[i]), .15 + .8 * (1 - style[i]))
            rows += [loose[:, None] * eye, .8 * eye]
            want += [loose * (rest - d.qpos[adr]), .8 * (last - d.qpos[adr])]
            A, y = np.vstack(rows)[:, move], np.concatenate([np.ravel(w_) for w_ in want])
            step = np.zeros(m.nv)
            step[move] = np.linalg.solve(A.T @ A + 1e-6 * np.eye(len(move)), A.T @ y)
            mj.mj_integratePos(m, d.qpos, step, 1.)
            lo, hi = m.jnt_range[joints].T
            d.qpos[adr] = np.clip(d.qpos[adr], lo + .02, hi - .02)
        mj.mj_kinematics(m, d)
        errors.append([np.linalg.norm(targets[i][f][0] - d.site(nm).xpos) for f, nm in enumerate(("g1_left_foot", "g1_right_foot"))])
        Q.append(d.qpos.copy())
    return np.array(Q), np.array(errors), dict(root=root, adr=adr, names=names, u=u, v_up=v_up, leg=leg, front=front)


def overlap(m, Q):
    """How deep each foot is inside the board, front then rear, in metres."""
    d, name = mj.MjData(m), lambda g: m.geom(g).name
    deck = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("board").id and m.geom_contype[g]]
    feet = [[g for g in range(m.ngeom) if name(g).startswith(f"g1_{side}_foot")] for side in ("left", "right")]
    out = np.zeros((2, len(Q)))
    for i, q in enumerate(Q):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        for k in (0, 1):
            out[k, i] = max(0., -min(mj.mj_geomDistance(m, d, a, b, .05, None) for a in feet[k] for b in deck))
    return out


def spread(v):
    """Widen a correction slightly in time so it does not add a jerk."""
    w = np.exp(-.5 * (np.arange(-6, 7) / 2.5) ** 2)
    wide = np.max([np.roll(v, k) for k in range(-3, 4)], 0)
    return np.convolve(np.pad(wide, 6, "edge"), w / w.sum(), "valid")


def make(human, air=.34, height=.18, speed=1.2, slide=.7, tail=1.45, lead=.75):
    m, h = build(), dict(np.load(human))
    p = plan(h, m, air, height, speed, slide, lead=lead, tail=tail)
    t = p["t"]
    raise_foot = np.zeros((2, len(t)))
    for _ in range(4):  # Lift a shoe wherever its edge would cut into the tilted deck, then solve again.
        Q, err, info = solve(h, m, p, raise_foot)
        cut = overlap(m, Q)
        raise_foot += np.array([spread(np.clip(c - .001, 0, None)) for c in cut])
    adr, root = info["adr"], info["root"]
    # Remove jitter without blurring the pop much.
    w = np.exp(-.5 * (np.arange(-4, 5) / 1.6) ** 2); w /= w.sum()
    joint = np.stack([np.convolve(np.pad(Q[:, j], 4, "edge"), w, "valid") for j in adr], 1)
    pos = np.stack([np.convolve(np.pad(Q[:, root + j], 4, "edge"), w, "valid") for j in range(3)], 1)
    pos[:, 0] = np.convolve(np.pad(Q[:, root] - speed * t, 4, "edge"), w, "valid") + speed * t
    rq = Q[:, root + 3:root + 7] * np.sign((Q[:, root + 3:root + 7] * Q[:1, root + 3:root + 7]).sum(1, keepdims=True))
    rq = np.stack([np.convolve(np.pad(rq[:, j], 4, "edge"), w, "valid") for j in range(4)], 1)
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
    k = np.arange(0, len(t), 4)
    u, s = info["u"], p["s"]
    front_on = (t < p["pop"] - .06) | (s > .24)
    rear_on = (t < p["pop"] + .005) | (s > .20)
    down = (t < p["pop"] - .01) | (t >= p["land"])
    return dict(fps=50, root_pos=pos[k], root_quat=rq[k], joint_pos=joint[k], joint_names=[x[3:] for x in info["names"]],
                board_pos=np.array([q[0] for q in p["boards"]])[k], board_quat=np.array([quat(q[1]) for q in p["boards"]])[k],
                front_on=front_on[k], rear_on=rear_on[k], tail_down=(abs(t - p["pop"]) <= .012)[k], wheels_down=down[k],
                foot_weight=np.stack([np.where(front_on, 1., .5), np.where(rear_on, 1., .6)], 1)[k],
                t_pop=p["pop"], t_catch=float(t[np.argmax((t > p["pop"]) & front_on & rear_on)]), t_land=p["land"],
                speed=speed, air=air, height=height), dict(p=p, err=err, info=info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", default="assets/human_ollie.npz")
    parser.add_argument("--out", default="assets/ollie.npz")
    parser.add_argument("--air", type=float, default=.34)
    parser.add_argument("--height", type=float, default=.18)
    parser.add_argument("--speed", type=float, default=1.2)
    parser.add_argument("--tail", type=float, default=1.45, help="seconds of riding after the landing")
    parser.add_argument("--lead", type=float, default=.75, help="seconds of riding before the crouch is complete")
    a = parser.parse_args()
    ref, extra = make(a.human, a.air, a.height, a.speed, tail=a.tail, lead=a.lead)
    np.savez(a.out, **ref)
    p, e = extra["p"], extra["err"]
    q = ref["joint_pos"]; vel = abs(np.diff(q, axis=0)) * 50
    print(f"{len(q)} frames, pop {ref['t_pop']:.2f} s, catch {ref['t_catch']:.2f} s, land {ref['t_land']:.2f} s, tail strikes at {np.degrees(p['touch']):.1f} deg, peak tilt {np.degrees(p['pitch'].max()):.1f} deg")
    print(f"takeoff speed {extra['info']['v_up']:.2f} m/s, foot error max {100*e.max():.1f} cm, mean {100*e.mean():.2f} cm")
    j = np.unravel_index(vel.argmax(), vel.shape); print(f"fastest joint {ref['joint_names'][j[1]]} {vel.max():.1f} rad/s at {j[0]/50:.2f} s")
    print(Path(a.out).resolve())
