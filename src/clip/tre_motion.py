"""Recover the original 24 Hz cadence of CJ's 60 Hz screen captures, then use M3 GVHMR."""
from pathlib import Path
import subprocess
import sys

import numpy as np


def main(name):
    folder = Path("runs/m5", name).resolve()
    pose = np.load(folder / "pose.npz")
    # The player UI changes while the same picture is still displayed near the MOV edit.
    change = np.abs(np.diff(pose["kp"][..., :2], axis=0)).mean((1, 2))
    select = np.r_[0, 1 + np.flatnonzero(change > .5)]
    np.savez(folder / "features.npz", **{k: v if k == "size" else v[select] for k, v in pose.items()})
    tau = np.arange(len(select)) / 24
    np.savez(folder / "clock.npz", first=0, tau=tau)
    subprocess.run([sys.executable, Path(__file__).with_name("motion.py"),
                    folder / "features.npz", folder / "clock.npz", folder / "motion.npz", "4"], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
