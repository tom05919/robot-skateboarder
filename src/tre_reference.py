"""Retarget CJ2 to the G1. Body reference only, with no airborne board trajectory."""
from pathlib import Path

import mujoco as mj
import numpy as np

from .g1 import build
from .reference import AXLE_X, board_pose, deck_surface, ease, overlap, rot_y, rot_z, solve, spread, strike_angle


def plan(h, m):
    # Shorten the flight for the G1. The recorded pre-pop sequence starts in a crouch.
    pop, air, speed = 1., .38, 1.2
    land = pop + air
    t = np.arange(0., land + 1.45, .005)
    u = np.clip((t - pop) / air, 0., 1.)
    duration = h["events"][-1]
    s = t - pop + u * (duration - air)
    sink, settle = ease(t, .16, .72), ease(t, land + .38, land + .95)
    get = lambda k: np.stack([np.interp(s, h["time"], col) for col in h[k].reshape(len(h["time"]), -1).T], 1)
    # Only the rolling and tail-strike geometry is used. The IK solver needs a
    # moving origin in flight, but there is no measured airborne deck pose.
    # CJ2 pictures 4-6 show increasing tilt right up to impact. Easing to
    # zero speed at strike would take the downward velocity out of the scoop.
    pitch = strike_angle(m) * np.clip((t - pop + .115) / .115, 0, 1)**1.6
    pitch *= 1 - ease(t, pop, pop + .16)
    boards = [board_pose(speed * a - AXLE_X, 0, angle) for a, angle in zip(t, pitch)]
    a, b = np.searchsorted(t, [pop, land])
    # Left foot facing the nose, right toes over the tail pocket. Exact lateral
    # offsets on the narrower deck are estimates, all dimensions in metres.
    setup = np.array([[.045, .018], [-.273, -.024]])
    landing = np.array([[.17, 0.], [-.195, 0.]])
    joints = h["joints"]
    thigh = np.linalg.norm(joints[:, [1, 2]] - joints[:, [4, 5]], axis=-1)
    shin = np.linalg.norm(joints[:, [4, 5]] - joints[:, [7, 8]], axis=-1)
    human_leg = np.median(thigh + shin)
    shoe = get("shoe_dir").reshape(-1, 2, 3)
    yaw = np.clip(np.arctan2(shoe[..., 0], -shoe[..., 1]), -.48, .83) - np.pi / 2
    toe_down = -np.arcsin(shoe[..., 2])
    # Unweight the heel during extension. The back shoe pivots on the ball of
    # the foot, so the toe can load the tail even as the sole pitches down.
    heel_up = ease(t, pop - .15, pop - .075)
    free = np.column_stack([ease(t, pop - .045, pop + .075), heel_up])
    free *= (1 - ease(t, land - .095, land))[:, None]
    scoop = ease(t, pop - .09, pop + .035)
    ball = np.array([.085, 0., 0.])
    # Estimated path in deck coordinates. Start with some toe overhang,
    # then pull the pocket heelward (+Y) and toward the end of the tail.
    pocket = np.array([-.257, -.106, deck_surface(-.257)[0]])
    sweep = np.array([-.019, .051, deck_surface(-.276)[0] - pocket[2]])
    at_pop = rot_z(yaw[a, 1]) @ rot_y(toe_down[a, 1])
    follow = 1 - ease(t, pop, pop + .16)

    def targets(J, correction):
        # Preserve each ankle's excursion relative to the pelvis, including
        # side-to-side motion. Remove the endpoint offset to hit both stances.
        ank = J[:, [7, 8]]
        w = u[:, None, None]
        excursion = ank - ((1 - w) * ank[a] + w * ank[b])
        path = (1 - w) * setup + w * landing + excursion[..., :2] * [.71, .45]
        path[:a], path[b:] = setup, landing
        out = []
        for i, (pos, R) in enumerate(boards):
            pair = []
            for k in range(2):
                x, y = path[i, k]
                z, slope = deck_surface(x)
                if a < i < b:
                    start = boards[a][0] + boards[a][1] @ [*setup[k], deck_surface(setup[k, 0])[0] + .003]
                    end = boards[b][0] + [*landing[k], .0155]
                    point = (1 - u[i]) * start + u[i] * end + excursion[i, k] * [.71, .45, .71]
                    point[2] += .5 * 9.81 * air**2 * u[i] * (1 - u[i])
                else:
                    point = pos + R @ [x, y, z + .003]
                release = free[i, k]
                orient = rot_y((slope - pitch[i]) * (1 - release)) @ rot_z(yaw[i, k]) @ rot_y(release * toe_down[i, k])
                if k == 1 and i <= a:
                    pivot = pos + R @ (pocket + sweep * scoop[i]) - orient @ ball
                    point += heel_up[i] * (pivot - point)
                elif k == 1 and i < b:
                    # Follow through from the same contact point, then rejoin CJ's flight.
                    pivot = boards[a][0] + boards[a][1] @ (pocket + sweep * scoop[i]) - at_pop @ ball
                    point += follow[i] * (pivot - start)
                point[2] += correction[k, i]
                pair.append((point, orient))
            out.append(pair)
        return path[:, 0, 0], out

    return dict(t=t, s=s, pop=pop, land=land, sink=sink, settle=settle, get=get,
                boards=boards, foot_targets=targets, arm_weight=1., human_leg=human_leg, rise=-h["time"][0], speed=speed)


def clear_arms(m, Q, info):
    """Widen only the arm swings that would hit the G1's hips or knees."""
    d = mj.MjData(m)
    sides = ("left", "right")
    roll = [info["adr"][info["names"].index("g1_" + s + "_shoulder_roll_joint")] for s in sides]
    extra = np.zeros((len(Q), 2))
    for i, q in enumerate(Q):
        d.qpos[:] = q
        for _ in range(20):
            mj.mj_forward(m, d)
            hits = set()
            for contact in d.contact:
                for g in contact.geom:
                    name = m.body(m.geom_bodyid[g]).name
                    if "wrist" in name or "elbow" in name:
                        hits.add(sides.index(name.split("_")[1]))
            if not hits:
                break
            for side in hits:
                extra[i, side] += .04
                d.qpos[roll[side]] += .04 * (1 - 2 * side)
    # Start making room before contact and relax gradually afterwards.
    dt = np.subtract.outer(np.arange(len(Q)), np.arange(len(Q))) / 50
    widening = (np.exp(-.5 * (dt / .085)**2)[..., None] * extra).max(1)
    Q[:, roll] += 1.06 * widening * [1, -1]


def rear_gap(m, poses):
    """Signed distance from the rear shoe to the grip, including the curved kick."""
    d = mj.MjData(m)
    rear = [g for g in range(m.ngeom) if m.geom(g).name.startswith("g1_right_foot")]
    deck = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("board").id and m.geom_contype[g]]
    gaps = []
    for pose in poses:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        gaps.append(min(mj.mj_geomDistance(m, d, a, b, .05, None) for a in rear for b in deck))
    return np.array(gaps)


def filtered_poses(Q, root):
    # Filter at 200 Hz, then sample at the policy's 50 Hz. Align quaternion signs.
    rq = Q[:, root + 3:root + 7]
    rq *= np.sign(rq @ rq[0])[:, None]
    weights = np.exp(-.5 * (np.arange(-5, 6) / 2.)**2)
    weights /= weights.sum()
    filtered = np.stack([np.convolve(np.pad(c, 5, "edge"), weights, "valid") for c in Q.T], 1)
    filtered[:, :root] = Q[:, :root]
    rq = filtered[:, root+3:root+7]
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
    return filtered


def make(human):
    h, m = dict(np.load(human)), build()
    # M3's shared solver measures leg extension from the hip to the lower ankle.
    for key, j in (("ankF", 7), ("ankR", 8)):
        h[key] = h["hip"] + h["joints"][:, j, [0, 2]]
    p = plan(h, m)
    t, pop, land = p["t"], p["pop"], p["land"]
    grounded = (t <= pop) | (t >= land)
    adjust = np.zeros((2, len(t)))
    k = np.arange(0, len(t), 4)
    strike = k[(t[k] >= pop - .16) & (t[k] <= pop)]
    release = (t >= t[strike[0]]) & (t < pop + .06)
    Q, err, info = solve(h, m, p, adjust)
    filtered = filtered_poses(Q, info["root"])
    for _ in range(4):
        cuts = overlap(m, filtered) * grounded
        lift = np.array([spread(np.maximum(c - .001, 0)) for c in cuts])
        # Smoothing across release lifts the toe too early. Fit signed distance
        # on the final 50 Hz poses, then taper the correction into flight.
        gap = rear_gap(m, filtered[strike])
        lift[1, release] = np.interp(t[release], np.r_[t[strike], pop + .06], np.r_[-gap - .001, 0.])
        adjust += lift
        Q, err, info = solve(h, m, p, adjust)
        filtered = filtered_poses(Q, info["root"])
    root = info["root"]
    Q = filtered[k]
    for _ in range(2):  # Widening can move a neighboring frame into contact.
        clear_arms(m, Q, info)
    # Reference-only poses for inspecting approach and landing. NaNs prevent
    # accidental use of a made-up flip as a board tracking or reward target.
    board = Q[:, :7].copy()
    board[~grounded[k]] = np.nan
    ref = dict(fps=50, root_pos=Q[:, root:root+3], root_quat=Q[:, root+3:root+7], joint_pos=Q[:, info["adr"]],
               joint_names=[x[3:] for x in info["names"]], support_pose=board, support_valid=grounded[k],
               t_pop=pop, t_land=land, speed=p["speed"], human_time=p["s"][k],
               t_front_catch=pop + h["events"][1] / h["events"][-1] * (land - pop),
               t_rear_catch=pop + h["events"][2] / h["events"][-1] * (land - pop))
    print("IK foot error mean / max (mm)", np.round(1000 * np.array([err.mean(), err.max()]), 1))
    print("Supported shoe penetration (mm)", round(1000 * overlap(m, Q[grounded[k]]).max(), 2))
    rate = np.abs(np.diff(ref["joint_pos"], axis=0)) * 50
    i, j = np.unravel_index(rate.argmax(), rate.shape)
    print("Peak joint speed", ref["joint_names"][j], round(rate[i, j], 1), "rad/s at", i/50)
    return ref


if __name__ == "__main__":
    ref = make(Path("assets/human_tre.npz"))
    np.savez("assets/tre.npz", **ref)
