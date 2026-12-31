"""Vary rolling speed and cue time independently while holding the initial stance fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import sys

import numpy as np

from src.board import WHEELS
from .evaluate import Simulation


def run(seed, tiny=False):
    rng = np.random.default_rng(61000 + seed)
    sim = Simulation(tiny=tiny)
    speed, sim.wait = rng.uniform(1., 1.4), rng.uniform(0, 4)
    v = sim.initial[1]
    delta = speed - v[sim.board_v]
    v[[sim.board_v, sim.robot_v]] += delta
    for name in WHEELS:
        v[sim.model.joint(name).dofadr[0]] += delta / sim.model.geom(name).size[0]
    result, fell, gap, duration, wait = sim.run()
    return seed, round(speed, 5), round(wait, 5), result, result == "ollie" and not fell, round(100*gap, 2), round(1000*duration, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "speed", "wait_s", "result", "still_up", "clearance_cm", "airtime_ms"])
    with ProcessPoolExecutor(6) as pool:
        writer.writerows(pool.map(partial(run, tiny=args.tiny), range(32)))
