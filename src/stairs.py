"""Flat ground, one stair, two stairs and three stairs, side by side in one world.

Each set has its own lane, LANE metres apart across the direction of travel, so where the board is says which stairs are ahead.
Every lane has the same landing, the ground at height zero. The run-up is a platform that ends at x = 0, and each stair is one drop.
"""

import mujoco as mj
import numpy as np

RISE, RUN = .178, .280  # 7 by 11 inches, a common size for real stairs. The robot is about three quarters of an adult's height.
LANE, MOST, LONG, WIDE = 20., 3, 30., 3.


def height(x, y):
    """Height of whatever is underneath a point, for numbers or torch tensors."""
    n = (y / LANE).round()
    h = 0 * x
    for k in range(MOST):  # The top of step k reaches out to x = (n - 1 - k) * RUN, and the platform is the last of them.
        h = h + RISE * ((n > k) & (x < (n - 1 - k) * RUN))
    return h


def add(spec):
    """Boxes for every set of stairs. Contact settings are the ground's own."""
    ground = spec.geom("ground")
    for n in range(1, MOST + 1):
        for k in range(n):
            top, end = RISE * (k + 1), (n - 1 - k) * RUN
            geom = spec.worldbody.add_geom(name=f"stair_{n}_{k}", type=mj.mjtGeom.mjGEOM_BOX, pos=[end - LONG / 2, n * LANE, top - RISE / 2], size=[LONG / 2, WIDE, RISE / 2])
            geom.friction, geom.solref, geom.solimp, geom.condim, geom.priority = ground.friction, ground.solref, ground.solimp, ground.condim, ground.priority
            geom.material, geom.group = ground.material, 1
