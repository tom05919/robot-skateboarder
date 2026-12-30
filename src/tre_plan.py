"""The planned tre flip the owner approved on 2026-12-29, as a start state and motor targets. Found by search, not learned.

  python -m src.tre_plan            # Replay it through the official scorer.
  python -m src.tre_plan --out runs/m5/ref/tre.npz   # And write the reference that src.train copies.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .board import WHEELS
from .events import flight, score, turned
from .g1 import build
from .ride import HZ, START, SUBSTEPS, trial
from .stand_up import fade, stand_up

PLAN, BODY = "assets/tre_plan.npz", "assets/tre.npz"
FPS = HZ // SUBSTEPS
FLAT = 7  # Frames from touchdown until both feet are flat on the deck.
BLIND_S = 1.  # The plan is a blind replay and lasts 1.4 s after touchdown, so it cannot take the scorer's full ride-away check.


def rider(plan):
    """What src.ride.trial needs, starting from the plan's first state."""
    m = build()
    pelvis = m.body("g1_pelvis").id

    def start(d, speed):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = plan["qpos"], plan["qvel"]
    return SimpleNamespace(model=m, start=start, qadr=m.jnt_qposadr[m.actuator_trnid[:, 0]], board=m.body("board").id, pelvis=pelvis,
                           board_v=m.joint("deck").dofadr[0])


def replay(plan):
    """Play the motor targets. Returns the scorer's trace and the state at every control step."""
    r, states = rider(plan), []

    def policy(d):
        states.append((d.qpos.copy(), d.qvel.copy()))
        return plan["target"][len(states) - 1]
    trace = trial(r, policy, 0., len(plan["target"]) / FPS)
    return r, trace, *(np.array(x) for x in zip(*states))


def reference(plan, lead, ride):
    """Roll in, do the planned trick, stand up and roll away. Same layout as src.reference, plus exact speeds and commands.

    The plan is used until both feet are flat after landing. It then sinks into a deep backward lean, because its search only
    had to survive one second, so from there the rider stands up instead."""
    r, trace, q, v = replay(plan)
    if score(trace, "tre flip", BLIND_S) != "tre flip":  # The plan is blind, so another MuJoCo version can break it.
        raise RuntimeError(f"The plan does not land in MuJoCo {mj.__version__}. Write the reference with the version in requirements.txt.")
    m, n = r.model, len(q)
    root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
    body = np.load(BODY)
    first, speed = round((float(body["t_pop"]) - float(plan["before_pop"])) * FPS), float(body["speed"])
    hold = round(lead * FPS)
    total = hold + first + n + round(ride * FPS)
    Q, V, U = np.tile(q[0], (total, 1)), np.full((total, m.nv), np.nan), np.full((total, m.nu), np.nan)
    a = hold + first
    for i in range(a):  # The approach is Astra's body reference. Only its standing first pose repeats during the lead.
        k = max(i - hold, 0)
        Q[i, :7] = body["support_pose"][k]
        Q[i, root:root + 3], Q[i, root + 3:root + 7], Q[i, r.qadr] = body["root_pos"][k], body["root_quat"][k], body["joint_pos"][k]
        for x in (0, root):
            Q[i, x] -= speed * max(hold - i, 0) / FPS
    Q[a:a + n], V[a:a + n], U[a:a + n] = q, v, plan["target"]
    speed_out = np.linalg.norm(q[-1, :2] - q[-26, :2]) * FPS / 25  # Average over half a second, because the board wiggles under the rider.
    takeoff, touchdown = (a + s / SUBSTEPS for s in flight(trace))
    k = int(np.ceil(touchdown)) + FLAT
    Q[k:] = stand_up(m, Q[k:a + n].copy(), total - k, speed_out)
    V[k + 1:] = np.nan  # Only the plan's own part has exact speeds.
    # Motors are springs, so a command leads the pose. Fade that lead from the plan's to what holds the riding stance.
    calm = np.load(START)
    hold_lead = calm["target"] - calm["qpos"][r.qadr]
    for i in range(k, a + n - 1):
        s = fade((i - k) / FPS, 1.)
        ahead = (1 - s) * (plan["target"][i - a] - q[i + 1 - a, r.qadr]) + s * hold_lead
        U[i] = np.clip(Q[i + 1, r.qadr] + ahead, *m.actuator_ctrlrange.T)
    U[a + n - 1:] = np.nan
    step = lambda flag: np.concatenate([[flag[0]], flag.reshape(n, SUBSTEPS).any(1)[:-1]])  # What happened on the way to each state.
    on = {}
    for name, flag in (("front_on", trace.front_foot), ("rear_on", trace.rear_foot), ("tail_down", trace.tail_ground), ("wheels_down", trace.wheels)):
        x = np.full(total, name != "tail_down")
        x[a:k + 1] = step(flag)[:k + 1 - a]
        on[name] = x
    foot = np.ones((total, 2))  # How much each foot's place on the deck matters. Not at all in the air, until just before its catch.
    for i, name in enumerate(("front_on", "rear_on")):
        k = np.arange(total)
        off, back = np.flatnonzero(~on[name] & (k > takeoff - 2))[0], np.flatnonzero(on[name] & (k > takeoff + 5))[0]
        foot[off:back, i] = 0
        foot[back - 2:back, i] = 1 / 3, 2 / 3
    catch = a + int(np.flatnonzero(trace.front_foot & (trace.time_s * FPS > takeoff - a + 5))[0]) // SUBSTEPS
    return dict(fps=FPS, root_pos=Q[:, root:root + 3], root_quat=Q[:, root + 3:root + 7], joint_pos=Q[:, r.qadr], joint_names=body["joint_names"],
                board_pos=Q[:, :3], board_quat=Q[:, 3:7], foot_weight=foot, speed=speed, qpos=Q, qvel=V, target=U,
                t_pop=np.ceil(takeoff) / FPS, t_catch=catch / FPS, t_land=np.ceil(touchdown) / FPS, trick="tre flip", **on)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lead", type=float, default=.6, help="seconds of plain rolling before the crouch")
    parser.add_argument("--ride", type=float, default=1.2, help="seconds of rolling away after the plan ends")
    a = parser.parse_args()
    plan = np.load(PLAN)
    trace = replay(plan)[1]
    up, down = flight(trace)
    spin, flip = np.degrees(turned(trace, max(0, up - 480), down + 160))
    print(f"score over {BLIND_S:.0f} s of riding: {score(trace, 'tre flip', BLIND_S)}. Spin {spin:.0f}, flip {flip:.0f} degrees, {1000 * (down - up) / HZ:.0f} ms in the air")
    if a.out:
        ref = reference(plan, a.lead, a.ride)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, **ref)
        print(f"{a.out}: {len(ref['root_pos'])} frames, pop {ref['t_pop']:.2f} s, catch {ref['t_catch']:.2f} s, land {ref['t_land']:.2f} s")
