"""50 Hz controller. All angles in radians, in src.g1 actuator order."""

from pathlib import Path

import numpy as np

# The cue gives us 1.3 s until the pop. Balance until 0.4 s before it.
BEGIN = 45
PHASES = (0, 5, 9, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 30, 32)


class Ollie:
    def __init__(self):
        with np.load(Path(__file__).with_name("gains.npz")) as g:
            self.rest = g["ride"] / 10000
            self.center = np.r_[g["center"] / 10000, np.zeros(32)]
            self.balance = g["steady"] * g["factor"].astype(float)
            self.balance[:, 31:] /= 6
            poses = g["poses"] / 10000
            self.moves = np.tile(self.rest, (len(poses), 1))
            self.moves[:, [*range(12), 13, 14, 16]] = poses
            self.moves[:, 23] = -self.moves[:, 16]
            self.expected = g["offset"] / 10000
            self.gain = g["jump"] * g["units"].astype(float)
        self.correction = np.zeros(12)

    def __call__(self, q, qd, gyro, gravity, since_cue):
        """Return motor targets. since_cue counts control ticks and is negative while waiting."""
        state = np.concatenate(([-gravity[1], gravity[0]], q, gyro, qd))
        i = since_cue - BEGIN
        if not 0 <= i < len(self.moves):
            error = state - self.center
            if since_cue > 85:
                # With the feet planted again, approximate sole pitch by summing
                # the leg angles. Let the soles tilt a little and damp body sway.
                legs = error[2:14].reshape(2, 6)
                sole = error[1] + legs[:, [0, 3, 4]].sum() / 2
                error[1] += .04 * gyro[1] - .3 * sole
            return self.rest - self.balance @ error

        # Hold each correction until the next phase. Use tilt, legs and waist,
        # with angular speeds expressed as the change over two control ticks.
        if i in PHASES:
            j = PHASES.index(i)
            seen = np.concatenate((state[:17], .04 * state[31:49]))
            error = np.clip(seen - self.expected[j], -.15, .15)
            self.correction = np.clip(error @ self.gain[j], -.15, .15)
        command = self.moves[i].copy()
        command[:12] -= self.correction
        return command
