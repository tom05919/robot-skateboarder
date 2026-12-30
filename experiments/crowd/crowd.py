"""Hundreds of robots out to the horizon, doing ollies and tre flips together. Every one is its own simulated attempt by the same
policy from its own start, scored by src.events, and shown whether it landed or not. They are only drawn together, so they cannot touch.

  python experiments/crowd/crowd.py simulate policy.npz crowd.npz      # On processors. The policy file comes from src.train.export.
  python experiments/crowd/crowd.py render crowd.npz crowd.mp4         # On a graphics card, with MUJOCO_GL=egl.
  python experiments/crowd/crowd.py still crowd.npz crowd.png          # A few small frames, to check the picture first.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

sys.path.insert(0, ".")
from src.events import flight, score  # noqa: E402
from src.g1 import build  # noqa: E402
from src.ride import trial  # noqa: E402
from src.skate import Skater  # noqa: E402

FPS, BEFORE, AFTER = 50, 60, 135  # Control frames kept before and after the planned pop. All robots pop together.
AZ, EL, DIST, LOOK, FAR = np.radians(122), np.radians(-20.5), 8.6, np.array([0., 0., .35]), 56.  # The view the owner liked.
W, H = 1920, 1080


def grid():
    """Places on a regular grid that the camera can see, nearest first."""
    forward = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
    eye, side, rows = LOOK - DIST * forward, np.array([np.sin(AZ), -np.cos(AZ)]), []
    for i in range(-60, 61):
        for j in range(-60, 61):
            p = np.array([i * 1.75 + .4, j * 1.95])
            v = p - eye[:2]
            z, across = v @ forward[:2] / np.linalg.norm(forward[:2]), v @ side
            if 2.4 < z < FAR and abs(across) < .8 * z + 1.6:
                rows.append((z, *p))
    return np.array(sorted(rows))[:, 1:]


def attempt(job):
    path, trick, start = job
    s = Skater(path, trick=trick)
    s.reset(start=start, cue=.3)
    poses, pop = [], .3 + (int(s.z["pop"]) - int(s.z["hold"])) / FPS

    def act(d):
        poses.append(d.qpos.copy())
        return s(d)
    t = trial(s, act, 0., pop + 4.)
    k = round(pop * FPS)
    q = np.array(poses[k - BEFORE:k + AFTER], np.float32)
    root = s.robot_q
    q[:, [root, root + 1]] -= q[BEFORE, :2]
    q[:, :2] -= q[BEFORE, :2].copy()  # Everyone passes their own place on the grid at the pop.
    return q, score(t, trick) == trick, bool((t.foot_ground | t.body_ground).any()), flight(t) is not None


def simulate(policy, out):
    n, tricks = len(grid()), np.random.default_rng(0).permutation(["ollie", "tre flip"] * 1000)
    seen, jobs = {"ollie": 0, "tre flip": 0}, []
    for trick in tricks[:n]:
        jobs.append((policy, str(trick), seen[trick]))
        seen[trick] += 1
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 6))) as pool:
        q, won, fell, _ = zip(*pool.map(attempt, jobs, chunksize=4))
    np.savez_compressed(out, q=np.array(q), won=won, fell=fell, trick=tricks[:n])
    for trick in seen:
        rows = tricks[:n] == trick
        print(f"{trick}: {np.array(won)[rows].sum()} of {rows.sum()} landed, {np.array(fell)[rows].sum()} touched the ground")


def render(source, out, still=False):
    from PIL import Image, ImageDraw, ImageFont
    z, places, m = np.load(source), grid(), build()
    q, won, trick = z["q"].astype(float), z["won"], z["trick"]
    q[:, :, :2] += places[:, None]
    root = m.joint("g1_floating_base_joint").qposadr[0]
    q[:, :, root:root + 2] += places[:, None]
    speed = np.median(q[:, BEFORE, 0] - q[:, 0, 0]) / BEFORE  # Metres per frame. The camera rolls along with the crowd.
    v, g, far = m.vis, m.vis.global_, m.stat.extent
    g.offwidth, g.offheight, v.quality.shadowsize, v.map.znear = W, H, 8192, .02
    v.map.fogstart, v.map.fogend, v.map.zfar, v.map.shadowclip = 14 / far, 58 / far, 80 / far, 34 / far
    v.rgba.fog[:] = v.rgba.haze[:] = [.20, .27, .37, 1]
    camera, option, nudge, data = mj.MjvCamera(), mj.MjvOption(), mj.MjvPerturb(), [mj.MjData(m) for _ in q]
    camera.elevation, camera.azimuth, camera.distance = np.degrees(EL), np.degrees(AZ), DIST
    big, small = ImageFont.load_default(size=44), ImageFont.load_default(size=32)
    counts = "      ".join(f"{name}s landed: {won[trick == name].sum()} of {(trick == name).sum()}" for name in ("ollie", "tre flip")).replace("ollies", "Ollies").replace("tre flips", "Tre flips")

    def draw(r, t, note):
        a = min(int(t), q.shape[1] - 2)
        for i, d in enumerate(data):
            step = np.zeros(m.nv)
            mj.mj_differentiatePos(m, step, 1, q[i, a], q[i, a + 1])
            d.qpos[:] = q[i, a]
            mj.mj_integratePos(m, d.qpos, step, t - a)
            mj.mj_kinematics(m, d) if i else mj.mj_forward(m, d)
        camera.lookat[:] = LOOK + [speed * (t - BEFORE), 0, 0]
        r.update_scene(data[0], camera=camera)
        r.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        for d in data[1:]:
            mj.mjv_addGeoms(m, d, option, nudge, mj.mjtCatBit.mjCAT_DYNAMIC, r.scene)
        image = Image.fromarray(r.render())
        pen = ImageDraw.Draw(image, "RGBA")
        pen.rectangle((0, H - 172, W, H), fill=(10, 18, 30, 190))
        pen.text((40, H - 156), "One policy, two tricks. It cannot see the board", "#f2f6fa", big)
        pen.text((40, H - 68), counts if t > BEFORE + 85 else f"{len(q)} separate attempts, {note}", "#5fe0c0" if t > BEFORE + 85 else "#a7b9ce", small)
        return image
    with mj.Renderer(m, H, W, max_geom=160 * len(q)) as r:
        if still:
            frames = [np.array(draw(r, t, "full speed").resize((960, 540))) for t in (30., BEFORE + 9., BEFORE + 14., BEFORE + 100.)]
            Image.fromarray(np.vstack((np.hstack(frames[:2]), np.hstack(frames[2:])))).save(out)
            print("shapes drawn", r.scene.ngeom, "of", r.scene.maxgeom)
            return
        import imageio_ffmpeg
        video = imageio_ffmpeg.write_frames(out, (W, H), fps=60, quality=8, macro_block_size=8)
        next(video)
        last = q.shape[1] - 1
        for note, step, begin, end in (("full speed", FPS / 60, 0, last), ("quarter speed", FPS / 240, BEFORE - 12, BEFORE + 40)):
            for t in np.arange(begin, end, step):
                video.send(draw(r, t, note).tobytes())
        video.close()


if __name__ == "__main__":
    what, source, out = sys.argv[1:4]
    simulate(source, out) if what == "simulate" else render(source, out, what == "still")
