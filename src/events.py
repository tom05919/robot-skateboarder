"""Turn raw contacts into trick phases, then judge an attempt. Training never sees this score."""

import numpy as np

from .stairs import RISE

# The owner approved these limits on 2026-12-29, after an audit of the first version. TRAINING_LOG.md has the evidence.
MIN_AIR_S, MIN_GAP_M, MAX_TURN = .10, .05, np.deg2rad(45)
CATCH_S, RIDE_AWAY_S, MIN_ROLL_M_S = .10, 2.5, .05
LAPSE_S = .05  # After landing, a foot, the wheels or the rolling speed may lapse for less than this. A single physics step decides nothing.
# Whole turns of the board (spin, flip) for a regular rider. Backside spin and kickflip are both negative.
TURNS = {"ollie": (0, 0), "tre flip": (-2 * np.pi, -2 * np.pi)}
REAR_AXLE = .199  # Metres from the middle of the board back to its rear wheels. The owner approved the stairs rules on 2026-12-30.
SETUP_S, FREE_S = .30, .05  # Turns are counted from this long before takeoff. The board must be off both feet this long.


def intervals(flag):
    edges = np.flatnonzero(np.diff(np.asarray(flag, int), prepend=0, append=0))
    return edges.reshape(-1, 2)


def debounce(flag, t, gap=.005, blip=0.0):
    """Join contacts separated by less than `gap` seconds, then drop any shorter than `blip`."""
    out, dt = np.array(flag, bool), t[1] - t[0]
    for limit, value in ((gap, True), (blip, False)):
        for a, b in intervals(out != value):
            if (b - a) * dt < limit and (value is False or (a > 0 and b < len(out))):
                out[a:b] = value
    return out


def flight(trace):
    """Longest stretch with no part of the board on the ground, as sample indices."""
    touching = debounce(trace.wheels | trace.tail_ground | trace.deck_ground, trace.time_s)
    air = intervals(~touching)
    return max(air, key=lambda s: s[1] - s[0]) if len(air) else None


def events(trace):
    """Ordered (time, name) list. Phases may overlap, so each one is found on its own."""
    t, found = trace.time_s, []
    aboard = [debounce(f, t, blip=.005) for f in (trace.front_foot, trace.rear_foot)]
    if aboard[0][:80].any() and aboard[1][:80].any():
        found.append((t[0], "setup"))
    low = np.flatnonzero(trace.pelvis_z_m < trace.pelvis_z_m[0] - .03)
    if low.size:
        found.append((t[low[0]], "crouch"))
    # A tail strike can last a couple of milliseconds, so it is joined but never dropped.
    found += [(t[a], "tail strike") for a, _ in intervals(debounce(trace.tail_ground, t))]
    air = flight(trace)
    if air is not None and (t[air[1] - 1] - t[air[0]]) >= .02:
        found.append((t[air[0]], "flight"))
        if air[1] < len(t):
            found.append((t[air[1]], "touchdown"))
    for name, foot in zip(("front", "rear"), aboard):
        found += [(t[b], f"{name} foot off") for _, b in intervals(foot) if b < len(t)]
        found += [(t[a], f"{name} foot catch") for a, _ in intervals(foot) if a > 80]
    down = debounce(trace.foot_ground | trace.body_ground, t, blip=.002)
    if down.any():
        found.append((t[down.argmax()], "rider on ground"))
    return sorted(found)


def turned(trace, a, b):
    """Spin of the nose about the vertical and flip about the board's own long axis between two samples.

    `spin_rad` turns with the deck, so it cancels out while the board is upside down. The nose's heading does not.
    Every sample counts, because after a full tre flip the board looks exactly as it did before."""
    heading = np.unwrap(trace.yaw_rad)
    return heading[b] - heading[a], trace.flip_rad[b] - trace.flip_rad[a]


def score(trace, trick="ollie", ride=RIDE_AWAY_S, stairs=0):
    """Return the trick's name or the first reason it was not one. `ride` is how long the rider must stay in control after landing.

    With `stairs`, the rear wheels must still be on the platform at the pop, nothing may touch a step after that, and the landing is on the ground below."""
    t = trace.time_s
    steady = lambda flag: debounce(flag, t, gap=LAPSE_S)
    if (trace.foot_ground | trace.body_ground).any():
        rider_down = t[(trace.foot_ground | trace.body_ground).argmax()]
    else:
        rider_down = np.inf
    air = flight(trace)
    airtime = 0 if air is None else (air[1] - air[0]) * (t[1] - t[0])
    if air is None or airtime < .02:
        return "board never left the ground"
    a, b = air
    before = (t >= t[a] - .10) & (t <= t[a])
    if not trace.tail_ground[before].any():
        return "no tail strike before takeoff"
    # Measured from where it popped, so that rolling off an edge is not a pop.
    if airtime < MIN_AIR_S or trace.gap_m[a:b].max() - stairs * RISE < MIN_GAP_M:
        return "weak pop"
    if rider_down < t[min(b, len(t) - 1)]:
        return "rider left the board"
    if b >= len(t):
        return "never landed"
    if stairs and (trace.stairs[a:].any() or trace.x_m[a] > REAR_AXLE):
        return "hit the stairs" if trace.stairs[a:].any() else "popped after the edge"
    if trick == "ollie":
        if abs(trace.spin_rad[b] - trace.spin_rad[a]) > MAX_TURN or abs(trace.flip_rad[b] - trace.flip_rad[a]) > MAX_TURN:
            return "wrong rotation"
    else:
        # The scoop turns the board before it leaves the ground, and a front foot may still be pressing it flat at
        # touchdown. So count from the setup until just after landing, whatever the tilt at the catch.
        free = intervals(~(debounce(trace.front_foot, t) | debounce(trace.rear_foot, t))[a:b])
        if not len(free) or (free[:, 1] - free[:, 0]).max() * (t[1] - t[0]) < FREE_S:
            return "board never left the feet"
        landed = min(b + int(CATCH_S / (t[1] - t[0])), len(t) - 1)
        got = turned(trace, max(0, a - int(SETUP_S / (t[1] - t[0]))), landed)
        if any(abs(x - want) > MAX_TURN for x, want in zip(got, TURNS[trick])):
            return "wrong rotation"
    after = (t >= t[b] + CATCH_S) & (t <= t[b] + CATCH_S + ride)
    if t[-1] < t[b] + CATCH_S + ride:
        return "recording too short"
    if not (steady(trace.front_foot)[after][0] and steady(trace.rear_foot)[after][0]):
        return "missed catch"
    wheels, feet = steady(trace.wheels)[after], steady(trace.front_foot & trace.rear_foot)[after]
    if rider_down <= t[after][-1] or not wheels.all() or not feet.all() or trace.upright[after].min() < .7:
        return "did not ride away"
    if trace.body_deck[after].any():  # A knee or a hand on the board is not a landing.
        return "held the board"
    if not steady(trace.vx_m_s >= MIN_ROLL_M_S)[after].all():
        return "stopped rolling"
    return trick
