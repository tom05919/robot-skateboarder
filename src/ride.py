"""M2. Check that the G1 can physically stand and roll on the board.

The balance controller here is a test tool. It reads the board's true state, so it must never be used
in the demo, in training data, or in a scored attempt. A trained policy does that job.
"""

import argparse

import mujoco as mj
import numpy as np

from .board import ASSETS, WHEELS, angles
from .events import events, score
from .g1 import build, solve_crouch

HZ = 1600
CONTROL_HZ = 50
SUBSTEPS = HZ // CONTROL_HZ
START = ASSETS / "start.npz"


class Rider:
    """Model, resting state and balance gains. Build once, then run many trials."""

    def __init__(self, trucks=1.0):
        self.model = m = build(HZ)
        for name in ("front_pivot", "rear_pivot"):
            joint = m.joint(name)
            m.jnt_stiffness[joint.id] *= trucks
            m.dof_damping[joint.dofadr[0]] *= trucks
        self.joints = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
        self.qadr, self.vadr = m.jnt_qposadr[self.joints], m.jnt_dofadr[self.joints]
        self.pelvis, self.board = m.body("g1_pelvis").id, m.body("board").id
        self.robot_v = m.body_dofadr[self.pelvis]
        self.board_q, self.board_v = m.joint("deck").qposadr[0], m.joint("deck").dofadr[0]
        self.robot_q = m.jnt_qposadr[m.body_jntadr[self.pelvis]]
        self.kp = m.actuator_gainprm[:, 0]
        self.qpos, self.target, self.leftover = self._settle()
        self.gain = {}

    def _settle(self):
        """Find the resting state. A test fixture holds the pelvis upright here and is never used in a trial."""
        m = self.model
        com_y = 0.0
        turning = slice(self.robot_v + 3, self.robot_v + 6)
        for _ in range(6):
            d = mj.MjData(m)
            d.qpos[:] = start = solve_crouch(m, com_y=com_y)
            error, force = np.zeros(m.nv), np.zeros(m.nv)
            for _ in range(HZ):
                mj.mj_differentiatePos(m, error, 1, d.qpos, start)
                force[self.vadr] = 400 * error[self.vadr] - 4 * d.qvel[self.vadr]
                force[turning] = 5e3 * error[turning] - 150 * d.qvel[turning]
                d.ctrl[:] = d.qpos[self.qadr]
                d.qfrc_applied[:] = force
                mj.mj_step(m, d)
            com_y -= d.subtree_com[self.pelvis][1]  # Balanced means the fixture has nothing left to do.
        motor = force[self.vadr] + d.qfrc_actuator[self.vadr]
        return d.qpos.copy(), d.qpos[self.qadr] + motor / self.kp, force[turning].copy()

    def balance(self, speed=0.0):
        """Linear-quadratic regulator. Linearize the physics at rest, then trade small errors against effort."""
        if speed in self.gain:
            return self.gain[speed]
        m, n = self.model, self.model.nv
        d = mj.MjData(m)
        self.start(d, speed)
        mj.mj_forward(m, d)
        A, B = np.empty((2 * n, 2 * n)), np.empty((2 * n, m.nu))
        mj.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
        # One control tick holds the same targets for every physics step inside it.
        Ad, Bd = np.eye(2 * n), np.zeros((2 * n, m.nu))
        for _ in range(SUBSTEPS):
            Ad, Bd = A @ Ad, A @ Bd + B

        jac_com, jac_board, jac_turn = np.empty((3, n)), np.empty((3, n)), np.empty((3, n))
        mj.mj_jacSubtreeCom(m, d, jac_com, self.pelvis)
        mj.mj_jacBody(m, d, jac_board, None, self.board)
        mj.mj_jacBody(m, d, None, jac_turn, self.pelvis)
        lean = jac_com - jac_board  # Center of mass relative to the board.
        Q = np.zeros((2 * n, 2 * n))
        Q[:n, :n] = 1000 * lean.T @ lean + 30 * jac_turn[:2].T @ jac_turn[:2]
        Q[n:, n:] = 10 * lean.T @ lean
        Q[self.vadr, self.vadr] += 1
        roll = self.board_v + 3
        Q[roll, roll] += 100
        R = 5 * np.eye(m.nu)
        # Drifting along the ground is free. A slight discount keeps that from blowing up the sum.
        Ad, Bd, P = .998 * Ad, .998 * Bd, Q.copy()
        for _ in range(2000):
            K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
            new = Q + Ad.T @ P @ (Ad - Bd @ K)
            new = (new + new.T) / 2
            done = abs(new - P).max() < 1e-7 * abs(new).max()
            P = new
            if done:
                break
        self.gain[speed] = K
        return K

    def start(self, d, speed=0.0):
        """Everything moves together: rider and deck at one speed, wheels already spinning to match."""
        mj.mj_resetData(self.model, d)
        d.qpos[:], d.ctrl[:] = self.qpos, self.target
        d.qvel[[self.board_v, self.robot_v]] = speed  # Both free joints use world axes for linear velocity.
        for wheel in WHEELS:
            d.joint(wheel).qvel[0] = speed / self.model.geom(wheel).size[0]

    def offset(self, d, speed):
        """State error seen from the board's own position and heading, so location and direction do not matter."""
        m = self.model
        q, v, dq = d.qpos.copy(), d.qvel.copy(), np.zeros(m.nv)
        w = d.xmat[self.board].reshape(3, 3)
        yaw = np.arctan2(w[1, 0], w[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        back, quat = np.array([np.cos(yaw / 2), 0, 0, -np.sin(yaw / 2)]), np.empty(4)
        origin = np.array([*d.qpos[self.board_q:self.board_q + 2], 0])
        for qa, va in ((self.board_q, self.board_v), (self.robot_q, self.robot_v)):
            q[qa:qa + 3] = turn @ (q[qa:qa + 3] - origin)
            mj.mju_mulQuat(quat, back, d.qpos[qa + 3:qa + 7])
            q[qa + 3:qa + 7] = quat
            v[va:va + 3] = turn @ v[va:va + 3]
        for wheel in WHEELS:
            q[m.joint(wheel).qposadr[0]] = self.qpos[m.joint(wheel).qposadr[0]]
        reference = self.qpos.copy()
        reference[self.board_q:self.board_q + 2] = 0
        reference[self.robot_q:self.robot_q + 2] -= self.qpos[self.board_q:self.board_q + 2]
        mj.mj_differentiatePos(m, dq, 1, reference, q)
        v[[self.board_v, self.robot_v]] -= speed
        for wheel in WHEELS:
            v[m.joint(wheel).dofadr[0]] -= speed / m.geom(wheel).size[0]
        return np.concatenate([dq, v])

    def steady(self, speed=0.0):
        """Test only. Balance using the full simulator state, including the board."""
        gain, limits = self.balance(speed), self.model.actuator_ctrlrange.T
        return lambda d: np.clip(self.target - gain @ self.offset(d, speed), *limits)

    def frozen(self):
        """Hold the crouch targets and never react."""
        return lambda d: self.target

    def jump(self, cue=.5, sideways=0.0):
        """An ordinary jump. Dip, straighten the legs hard, then hold the crouch. The board gets no help."""
        balance, names = self.steady(), [self.model.actuator(i).name for i in range(self.model.nu)]

        def pose(**angles):
            shift = np.zeros(self.model.nu)
            for i, name in enumerate(names):
                shift[i] = next((v for k, v in angles.items() if k in name), 0)
            return shift
        dip = pose(knee=.5, hip_pitch=-.3, ankle_pitch=-.2)
        push = pose(knee=-1.5, hip_pitch=.6 + sideways, ankle_pitch=.9)
        limits = self.model.actuator_ctrlrange.T

        def policy(d):
            t = d.time - cue
            if t < 0:
                return balance(d)
            if t < .2:
                return np.clip(balance(d) + dip * t / .2, *limits)
            return np.clip(self.target + (push if t < .36 else 0), *limits)
        return policy


def trial(rider, policy, speed=0.0, seconds=5.0, push=None, noise=0.0, seed=0):
    """Run one attempt and sample contacts at every physics step. `push` is (start s, length s, force xyz N)."""
    m, d = rider.model, mj.MjData(rider.model)
    rider.start(d, speed)
    rng = np.random.default_rng(seed)
    if noise:
        d.qpos[rider.qadr] += rng.uniform(-noise, noise, m.nu)
    # Label every geom once, so each contact is just a pair of labels.
    GROUND, WHEEL, TAIL, DECK, FRONT, REAR, BODY, STAIR = range(1, 9)
    label = np.zeros(m.ngeom, int)
    wheels = {m.joint(w).bodyid[0] for w in WHEELS}
    for g in range(m.ngeom):
        name, body = m.geom(g).name, m.geom_bodyid[g]
        if name == "ground":
            label[g] = GROUND
        elif name.startswith("stair"):
            label[g] = STAIR
        elif body in wheels:
            label[g] = WHEEL
        elif m.body_rootid[body] == rider.board:
            label[g] = TAIL if name == "tail" else DECK
        else:
            label[g] = FRONT if name.startswith("g1_left_foot") else REAR if name.startswith("g1_right_foot") else BODY
    solids = np.flatnonzero((label >= WHEEL) & (label <= DECK) & (m.geom_contype != 0))
    feet = [m.site("g1_left_foot").id, m.site("g1_right_foot").id]
    torso, rows, spin, flip = m.body("g1_torso_link").id, [], 0.0, 0.0
    dt, ground = m.opt.timestep, m.geom("ground").id
    for step in range(int(seconds * HZ)):
        if step % SUBSTEPS == 0:
            d.ctrl[:] = policy(d)
        d.xfrc_applied[torso, :3] = push[2] if push and push[0] <= d.time < push[0] + push[1] else 0
        mj.mj_step(m, d)
        pair = np.sort(label[d.contact.geom], axis=1) if d.ncon else np.empty((0, 2), int)
        touches = lambda a, b: bool(((pair[:, 0] == a) & (pair[:, 1] == b)).any())
        on = lambda a, b: touches(a, b) or a == GROUND and touches(b, STAIR)  # Stairs are ground too.
        pitch, roll, yaw = angles(d.xmat[rider.board])
        wx, _, wz = d.qvel[rider.board_v + 3:rider.board_v + 6]  # Deck axes, so these never wrap.
        flip, spin = flip + wx * dt, spin + wz * dt
        grounded = on(GROUND, WHEEL) or on(GROUND, TAIL) or on(GROUND, DECK)
        gap = 0.0 if grounded else min(mj.mj_geomDistance(m, d, ground, g, 5., None) for g in solids)
        deck = d.xmat[rider.board].reshape(3, 3)
        place = [(d.site_xpos[f] - d.xpos[rider.board]) @ deck for f in feet]
        rows.append((
            d.time, on(TAIL, FRONT) or on(DECK, FRONT), on(TAIL, REAR) or on(DECK, REAR),
            on(GROUND, FRONT) or on(GROUND, REAR), on(GROUND, BODY), on(GROUND, TAIL), on(GROUND, WHEEL), on(GROUND, DECK),
            gap, pitch, roll, yaw, spin, flip, *d.xpos[rider.board], d.qvel[rider.board_v],
            d.xpos[rider.pelvis][2], d.xmat[rider.pelvis].reshape(3, 3)[2, 2],
            *(d.subtree_com[rider.pelvis] - d.xpos[rider.board])[:2], *place[0][:2], *place[1][:2],
            (abs(d.actuator_force) / m.actuator_forcerange[:, 1]).max(), max(0., -d.contact.dist.min()) if d.ncon else 0.,
            on(WHEEL, BODY) or on(TAIL, BODY) or on(DECK, BODY), bool((pair[:, 1] == STAIR).any()),
        ))
    return np.rec.fromrecords(rows, names=[
        "time_s", "front_foot", "rear_foot", "foot_ground", "body_ground", "tail_ground", "wheels", "deck_ground",
        "gap_m", "pitch_rad", "roll_rad", "yaw_rad", "spin_rad", "flip_rad", "x_m", "y_m", "z_m", "vx_m_s",
        "pelvis_z_m", "upright", "com_x_m", "com_y_m", "front_x_m", "front_y_m", "rear_x_m", "rear_y_m",
        "torque_share", "penetration_m", "body_deck", "stairs",
    ])


def stood(t):
    """Both feet aboard at the end, nothing but the board ever touching the ground, and still upright."""
    last = t[-HZ // 2:]
    return bool(not t.foot_ground.any() and not t.body_ground.any() and t.upright.min() > .8
                and last.front_foot.all() and last.rear_foot.all())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rider = Rider()
    names = [rider.model.joint(j).name for j in range(rider.model.njnt)]
    np.savez(START, qpos=rider.qpos, target=rider.target, joints=names)
    shove = (.5, .1, np.array([0, -60, 0]))
    for name, policy, speed, push in (
        ("frozen pose", rider.frozen(), 0, None),
        ("stand", rider.steady(), 0, None),
        ("stand, 60 N shove", rider.steady(), 0, shove),
        ("roll 0.5 m/s", rider.steady(.5), .5, None),
        ("roll 1.0 m/s, 60 N shove", rider.steady(1.), 1., shove),
        ("jump without the board", rider.jump(), 0, None),
    ):
        t = trial(rider, policy, speed, 4, push)
        print(f"{name:26} {'stays on' if stood(t) else 'FALLS OR STEPS OFF':19} "
              f"board roll {np.degrees(abs(t.roll_rad).max()):4.1f} deg, end speed {t.vx_m_s[-1]:z.2f} m/s, "
              f"peak motor use {t.torque_share.max():4.0%}, trick score: {score(t)}")
        print(" " * 27 + ", ".join(f"{e} {x*1000:.0f} ms" for x, e in events(t)[:7]))
    print(f"Starting state saved in {START}")


if __name__ == "__main__":
    main()
