"""Film the default launch without loading any network or changing the simulated motion."""

import argparse
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np

from src.ride import HZ, SUBSTEPS
from .evaluate import Simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    sim = Simulation(tiny=args.tiny)
    result, fell, gap, duration, _ = sim.run()
    print(result, "fell", fell, "clearance", gap, "airtime", duration)
    if fell or result != "ollie":
        raise RuntimeError("Default run did not land cleanly")
    m = sim.model
    d = mj.MjData(m)
    sim.start(d)
    path = np.empty((5*HZ, m.nq))
    for i in range(len(path)):
        path[i] = d.qpos
        if i % SUBSTEPS == 0:
            d.ctrl[:] = sim.act(d)
        mj.mj_step(m, d)

    out = Path("runs/heuristic_ollie") / ("tiny.mp4" if args.tiny else "ollie.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 1080
    m.vis.global_.offwidth = m.vis.global_.offheight = size
    m.vis.quality.shadowsize = 2048
    m.vis.headlight.ambient[:] = [.39, .41, .45]
    m.vis.headlight.diffuse[:] = [.42, .41, .4]
    m.light_active[1] = False
    m.light_dir[0] = [.61, .44, -1]
    m.light_diffuse[0] = [.52, .49, .45]
    m.mat_rgba[m.material("g1_black").id, :3] = [.095, .115, .145]
    m.mat_texrepeat[m.material("concrete").id] = [1.3, 1.3]
    m.vis.rgba.haze[:3] = [.68, .76, .86]
    m.tex_data[:m.tex_adr[1]].reshape(-1, 3)[:] = [156, 184, 214]
    cam = mj.MjvCamera()
    cam.elevation, cam.distance = -8, 2.27
    t = np.arange(330) / 60
    speed = np.interp(t, [0, 1.12, 1.7, 3.32, 3.9, 5.5], [1, 1, .18, .18, 1, 1])
    frames = np.rint((.365 + np.cumsum(speed)/60)*HZ).astype(int)
    track = np.column_stack([np.convolve(path[:, k], np.hanning(753)/376, "same") for k in range(2)])
    movie = imageio_ffmpeg.write_frames(str(out), (size, size), fps=60, macro_block_size=1, quality=None,
                                        codec="libx264", output_params=["-crf", "16", "-movflags", "+faststart"])
    next(movie)
    with closing(movie), mj.Renderer(m, height=size, width=size) as render:
        for j, i in enumerate(frames):
            d.qpos[:] = path[i]
            mj.mj_forward(m, d)
            u = j / len(frames)
            cam.azimuth = 113 - 24*u
            cam.lookat[:] = [track[i, 0] + .09 - .11*u - .08*np.sin(np.pi*u), track[i, 1], .68]
            m.light_pos[0] = [track[i, 0]-1.22, track[i, 1]-.88, 2.]
            render.update_scene(d, camera=cam)
            # Same cosmetic visor as the project's first public clip.
            head = d.body("g1_torso_link")
            center = head.xpos + head.xmat.reshape(3, 3) @ np.array([.009, 0, .389])
            mj.mjv_initGeom(render.scene.geoms[render.scene.ngeom], mj.mjtGeom.mjGEOM_ELLIPSOID,
                            np.array([.057, .051, .058]), center, head.xmat, np.array([.049, .063, .084, 1.], np.float32))
            render.scene.ngeom += 1
            movie.send(render.render().tobytes())
    print(out)


if __name__ == "__main__":
    main()
