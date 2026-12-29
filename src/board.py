"""One-second, unpowered MuJoCo experiments for the M1 skateboard."""

import argparse
from math import asin, atan2, degrees
from pathlib import Path

import mujoco as mj
import numpy as np


ASSETS = Path(__file__).resolve().parents[1] / "assets"
OUTPUT = Path("runs/m1")
RATES = (1600, 3200)
WHEELS = ("rear_left", "rear_right", "front_left", "front_right")
# Lateral position (m) and initial vertical speed (m/s) of the passive probe.
PROBES = {
    "weak": (0.0, -4.0),
    "pop": (0.0, -4.8),
    "pop_left": (0.04, -4.8),
    "pop_right": (-0.04, -4.8),
}
LEANS = {"lean_left": 0.05, "lean_right": -0.05}
CASES = ("rest", "drop", "roll", *PROBES, *LEANS)


def setup(case, hz, trucks="sprung"):
    if case not in CASES:
        raise ValueError(case)
    scene = "pop.xml" if case in PROBES else "board.xml"
    spec = mj.MjSpec.from_file(str(ASSETS / scene))
    for name in ("front_truck", "rear_truck"):
        pivot = spec.body(name).joints[0]
        if trucks == "locked":
            spec.delete(pivot)  # Weld the hanger without introducing an arbitrarily stiff spring.
        elif trucks == "loose":  # The first M1 setting, too loose for a G1 to stand on.
            pivot.stiffness /= 4
            pivot.damping /= 4
        elif trucks != "sprung":
            raise ValueError(trucks)
    model = spec.compile()
    model.opt.timestep = 1 / hz
    data = mj.MjData(model)
    if case == "drop":
        data.joint("deck").qpos[2] += 0.05
    elif case == "roll" or case in LEANS:
        speed = 1.5
        data.joint("deck").qvel[0] = speed
        for wheel in WHEELS:
            data.joint(wheel).qvel[0] = speed / model.geom(wheel).size[0]
    elif case in PROBES:
        offset, speed = PROBES[case]
        model.body("probe").pos[1] = offset
        data.joint("strike").qvel[0] = speed
    return model, data


def angles(rotation):
    """Nose elevation, roll about +X, heading about +Z, all in radians."""
    r = rotation.reshape(3, 3)
    return asin(r[2, 0]), atan2(r[2, 1], r[2, 2]), atan2(r[1, 0], r[0, 0])


def load_rail(m, d, offset):
    """Bench test only. Ramp a vertical load on, hold it, then release it."""
    deck = d.body("board")
    point = deck.xpos + deck.xmat.reshape(3, 3) @ [0, offset, .005]
    fraction = np.clip(min(d.time - .05, .70 - d.time) / .15, 0, 1)
    force = np.array([0.0, 0.0, -300 * fraction])
    d.qfrc_applied[:] = 0
    mj.mj_applyFT(m, d, force, np.zeros(3), point, deck.id, d.qfrc_applied)
    return -force[2]


def steering(truck, yaw):
    # Each axle points along the hanger's local +Y. Project it into the ground plane.
    x, y, _ = truck.xmat.reshape(3, 3)[:, 1]
    return atan2(-x, y) - yaw


def simulate(case, hz, trucks="sprung"):
    m, d = setup(case, hz, trucks)
    ground = m.geom("ground").id
    tail = m.geom("tail").id
    probe = m.geom("probe").id if case in PROBES else None
    wheels = [m.joint(name).bodyid[0] for name in WHEELS]
    on_board = m.body_rootid[m.geom_bodyid] == m.body("board").id
    solids = np.flatnonzero(on_board & (m.geom_contype != 0))
    pivots = [d.joint(name) for name in ("front_pivot", "rear_pivot")] if trucks != "locked" else []
    jacobian = np.empty((3, m.nv))
    rows = []
    for _ in range(hz):
        # Sample contacts, poses, velocities and energy at the same pre-integration time.
        mj.mj_step1(m, d)
        load = load_rail(m, d, LEANS[case]) if case in LEANS else 0.0
        grounded = set()
        tail_down = False
        strike = False
        slip = 0.0
        for contact in d.contact:
            a, b = contact.geom
            if probe in (a, b):
                if tail not in (a, b) or d.time > .06:
                    raise RuntimeError(f"Unintended probe contact at {d.time:.6f} s in {case}")
                strike = True
            if ground in (a, b):
                other = b if a == ground else a
                tail_down |= other == tail
                body = m.geom_bodyid[other]
                if body in wheels:
                    grounded.add(body)
                    # Velocity of the wheel material at the ground contact, including spin.
                    mj.mj_jac(m, d, jacobian, None, contact.pos, body)
                    slip = max(slip, np.linalg.norm(jacobian[:2] @ d.qvel))

        clearance = min(mj.mj_geomDistance(m, d, ground, g, 10.0, None) for g in solids)
        deck = d.body("board")
        pitch, roll, yaw = angles(deck.xmat)
        pivot_angles = [joint.qpos[0] for joint in pivots] if pivots else [0, 0]
        rows.append((
            d.time, int(strike), int(tail_down), *(int(w in grounded) for w in wheels),
            *deck.xpos, d.joint("deck").qvel[0], pitch, roll, yaw,
            load, *pivot_angles, steering(d.body("front_truck"), yaw), steering(d.body("rear_truck"), yaw),
            d.site("nose_tip").xpos[2], clearance, slip, d.energy.sum(),
            max(0.0, -min(d.contact.dist, default=0.0)),
        ))
        mj.mj_step2(m, d)

    return np.rec.fromrecords(rows, names=[
        "time_s", "probe_tail", "tail_ground", *WHEELS,
        "x_m", "y_m", "z_m", "vx_m_s", "pitch_rad", "roll_rad", "yaw_rad",
        "load_n", "front_pivot_rad", "rear_pivot_rad", "front_steer_rad", "rear_steer_rad",
        "nose_z_m", "clearance_m", "wheel_slip_m_s", "energy_j", "penetration_m",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trucks", choices=("sprung", "loose", "locked"), default="sprung")
    trucks = parser.parse_args().trucks
    output = OUTPUT / trucks
    output.mkdir(parents=True, exist_ok=True)
    for hz in RATES:
        for case in CASES:
            trace = simulate(case, hz, trucks)
            path = output / f"{case}_{hz}.csv"
            np.savetxt(path, trace, fmt="%.10g", delimiter=",",
                       header=",".join(trace.dtype.names), comments="")
            print(f"{hz} Hz  {case:10}  ", end="")
            if case in LEANS:
                held = trace[hz // 2]
                print(f"roll {degrees(held.roll_rad):+.2f}°, "
                      f"front/rear steer {degrees(held.front_steer_rad):+.2f}° / "
                      f"{degrees(held.rear_steer_rad):+.2f}°, final yaw {degrees(trace.yaw_rad[-1]):+.2f}°")
            elif case in PROBES:
                hit = trace.time_s[trace.tail_ground == 1]
                time = f"{hit[0]*1000:.1f} ms" if hit.size else "no ground contact"
                lift = trace.nose_z_m.max() - trace.nose_z_m[0]
                rear_off = (trace.rear_left + trace.rear_right == 0) & (trace.time_s > .01)
                unload = trace.time_s[rear_off]
                release = f"{unload[0]*1000:.1f} ms" if unload.size else "never"
                print(f"tail {time}, nose lift {lift*100:.2f} cm, "
                      f"peak pitch {degrees(trace.pitch_rad.max()):.2f}°, "
                      f"rear wheels off {release}, final yaw {degrees(trace.yaw_rad[-1]):+.2f}°")
            else:
                print(f"travel {trace.x_m[-1]:z.3f} m, final speed {trace.vx_m_s[-1]:z.4f} m/s, "
                      f"peak wheel slip {trace.wheel_slip_m_s.max():.4f} m/s")
    print(f"Full physics traces saved in {output}")


if __name__ == "__main__":
    main()
