"""Unitree G1 from mjlab, placed on the M1 board in a balanced regular-stance crouch."""

import re
from pathlib import Path
from urllib.request import urlopen

import mujoco as mj
import numpy as np

from .board import ASSETS, WHEELS
from .stairs import add as add_stairs

G1 = ASSETS / "g1"
# mjlab v1.6.2. Training in M3 uses this same robot, so masses, feet and gains match.
SOURCE = ("https://raw.githubusercontent.com/mujocolab/mjlab/ee658c91dd674dae95028076920ebff15774c135/"
          "src/mjlab/asset_zoo/robots/unitree_g1/xmls/")

# Motor armature (kg m^2) and torque limit (N m) from mjlab's g1_constants.py.
SMALL, MEDIUM, LARGE, WRIST = (.0036098, 25.), (.0101775, 88.), (.0251019, 139.), (.0042500, 5.)
MOTORS = {
    r"(hip_pitch|hip_yaw|waist_yaw)_joint$": (MEDIUM, 1),
    r"(hip_roll|knee)_joint$": (LARGE, 1),
    r"(ankle_pitch|ankle_roll|waist_roll|waist_pitch)_joint$": (SMALL, 2),  # Two motors per linkage.
    r"(shoulder_\w+|elbow|wrist_roll)_joint$": (SMALL, 1),
    r"wrist_(pitch|yaw)_joint$": (WRIST, 1),
}
NATURAL_FREQ, DAMPING_RATIO = 2 * np.pi * 10, 2.0

STANCE = 0.19  # Each foot sits over its truck bolts, this far from the board's center.
CROUCH = {"knee": .75, "hip_pitch": -.45, "elbow": .9, "shoulder_pitch": .1}


def download():
    """Fetch the robot once. It is about 20 MB, so Git ignores it."""
    (G1 / "assets").mkdir(parents=True, exist_ok=True)
    xml = G1 / "g1.xml"
    if not xml.exists():
        xml.write_bytes(urlopen(SOURCE + "g1.xml", timeout=30).read())
    for name in re.findall(r'file="([^"]+)"', xml.read_text()):
        mesh = G1 / "assets" / name
        if not mesh.exists():
            mesh.write_bytes(urlopen(f"{SOURCE}assets/{name}", timeout=60).read())


def build(hz=1600, stairs=False):
    """The M1 board plus a free G1 with torque-limited position motors. Nothing joins them but contact."""
    spec = mj.MjSpec.from_file(str(ASSETS / "board.xml"))
    if stairs:
        add_stairs(spec)
    robot = mj.MjSpec.from_file(str(G1 / "g1.xml"))
    for geom in robot.geoms:
        if re.match(r"(left|right)_foot\d_collision", geom.name):
            # Shoe on grip tape. Match the board's contact settings so M1's estimates carry over.
            geom.priority, geom.condim = 1, 3
            geom.friction = [.9, .005, .0001]
            geom.solref, geom.solimp = [.0025, 1], [.35, .95, .001, .5, 2]
    for joint in robot.joints:
        if joint.type != mj.mjtJoint.mjJNT_HINGE:
            continue
        (armature, torque), count = next(v for k, v in MOTORS.items() if re.search(k, joint.name))
        joint.armature = armature * count
        kp = joint.armature * NATURAL_FREQ ** 2
        kd = 2 * DAMPING_RATIO * joint.armature * NATURAL_FREQ
        motor = robot.add_actuator(name=joint.name, target=joint.name, trntype=mj.mjtTrn.mjTRN_JOINT)
        motor.set_to_position(kp=kp, kv=kd)
        motor.forcelimited, motor.forcerange = True, [-torque * count, torque * count]
        motor.ctrllimited, motor.ctrlrange = True, joint.range
    spec.worldbody.add_frame().attach_body(robot.body("pelvis"), "g1_", "")
    model = spec.compile()
    model.opt.timestep = 1 / hz
    return model


def solve_crouch(m, height=.70, com_y=0.0):
    """Inverse kinematics. Feet flat over the bolts, toes toward -Y, center of mass over the board."""
    d = mj.MjData(m)
    root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
    joints = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
    posture = np.zeros(m.nu)
    for i in range(m.nu):
        name = m.actuator(i).name
        posture[i] = next((v for k, v in CROUCH.items() if k in name), 0)
        if "shoulder_roll" in name:
            posture[i] = .35 if "left" in name else -.35
    adr, dof = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    free = np.arange(m.body("g1_pelvis").dofadr[0], m.body("g1_pelvis").dofadr[0] + 6)
    move = np.concatenate([free, dof])
    # Regular stance. Turning the robot 90 degrees clockwise puts its left foot toward the nose.
    facing = np.array([np.sqrt(.5), 0, 0, -np.sqrt(.5)])
    d.qpos[root:root + 3] = [0, 0, height + .09]
    d.qpos[root + 3:root + 7] = facing
    d.qpos[adr] = posture
    deck_top = m.body("board").pos[2] + .0125  # The feet bridge the raised edges of the concave.
    feet = {"g1_left_foot": STANCE, "g1_right_foot": -STANCE}
    error, turn = np.zeros(3), np.zeros(4)
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))

    def orientation(xmat):
        quat, inverse = np.empty(4), np.empty(4)
        mj.mju_mat2Quat(quat, xmat)
        mj.mju_negQuat(inverse, quat)
        mj.mju_mulQuat(turn, facing, inverse)
        mj.mju_quat2Vel(error, turn, 1)
        return error.copy()

    for _ in range(200):
        mj.mj_forward(m, d)
        rows, wants = [], []
        for name, x in feet.items():
            site = d.site(name)
            mj.mj_jacSite(m, d, jp, jr, site.id)
            rows += [100 * jp, 30 * jr]
            wants += [100 * (np.array([x, 0, deck_top + .002]) - site.xpos), 30 * orientation(site.xmat)]
        mj.mj_jacSubtreeCom(m, d, jp, m.body("g1_pelvis").id)
        com = d.subtree_com[m.body("g1_pelvis").id]
        rows.append(50 * jp[:2]); wants.append(50 * (np.array([0, com_y]) - com[:2]))
        mj.mj_jacBody(m, d, jp, jr, m.body("g1_pelvis").id)
        rows.append(10 * jr); wants.append(10 * orientation(d.body("g1_pelvis").xmat))
        rows.append(np.eye(m.nv)[dof]); wants.append(posture - d.qpos[adr])
        J, e = np.vstack(rows)[:, move], np.concatenate(wants)
        step = np.zeros(m.nv)
        step[move] = np.linalg.solve(J.T @ J + 1e-6 * np.eye(len(move)), J.T @ e)
        mj.mj_integratePos(m, d.qpos, step, .5)
        d.qpos[adr] = np.clip(d.qpos[adr], *m.jnt_range[joints].T)
    return d.qpos.copy()


if __name__ == "__main__":
    download()
    m = build()
    robot = m.body("g1_pelvis").id
    print(f"robot mass {m.body_subtreemass[robot]:.2f} kg, board mass {m.body('board').subtreemass[0]:.3f} kg, "
          f"{m.nu} motors, nq {m.nq}, nv {m.nv}")
    for i in range(m.nu):
        a = m.actuator(i)
        print(f"{i:2} {a.name:28} range {np.degrees(a.ctrlrange[0]):7.1f} to {np.degrees(a.ctrlrange[1]):6.1f} deg   "
              f"kp {a.gainprm[0]:6.1f}  kd {-a.biasprm[2]:5.2f}  limit {a.forcerange[1]:5.0f} N m")
