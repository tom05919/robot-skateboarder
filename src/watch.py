"""Render recorded attempts from src.train.evaluate. Real time, then quarter speed around the ollie."""

import argparse
import ast
import re

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .g1 import build

FONT, BIG = ImageFont.load_default(size=22), ImageFont.load_default(size=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--attempts", type=int, nargs="+", help="attempt numbers. Default is the first success and first failure")
    parser.add_argument("--pop", type=float, default=1.14)
    a = parser.parse_args()
    z = np.load(a.npz)
    results = [ast.literal_eval(re.sub(r"np\.\w+\((.*?)\)", r"\1", r).replace("inf", "1e9")) for r in z["results"]]
    if a.attempts is None:
        a.attempts = [next((i for i, r in enumerate(results) if good(r)), None) for good in (
            lambda r: r["result"] == "ollie", lambda r: r["result"] != "ollie")]
        a.attempts = [i for i in a.attempts if i is not None]
    m = build()
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    d, camera = mj.MjData(m), mj.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.6, -8, 100
    video = imageio_ffmpeg.write_frames(a.out, (1280, 720), fps=50, quality=8)
    next(video)
    with mj.Renderer(m, height=720, width=1280) as renderer:
        for i in a.attempts:
            q, r = z[f"qpos_{i}"], results[i]
            title = "Landed and rode away" if r["result"] == "ollie" else f"Failed: {r['result']}"
            pop = float(z["pops"][i]) if "pops" in z else a.pop
            for speed, lo, hi in ((1., max(0, pop - 2), min(pop + 3.5, (len(q) - 1) / 50)), (.25, pop - .35, min(pop + .75, (len(q) - 1) / 50))):
                for t in np.arange(lo, hi, speed / 50):
                    k, w = int(t * 50), t * 50 % 1
                    step = np.zeros(m.nv)
                    mj.mj_differentiatePos(m, step, 1, q[k], q[min(k + 1, len(q) - 1)])
                    d.qpos[:] = q[k]
                    mj.mj_integratePos(m, d.qpos, step, w)
                    mj.mj_forward(m, d)
                    camera.lookat[:] = [d.qpos[0], d.qpos[1], .6]
                    renderer.update_scene(d, camera=camera)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.text((20, 28), title, "#f2f6fa", BIG, anchor="lm")
                    draw.text((20, 62), f"attempt {r['seed']}   {r['airtime'] * 1000:.0f} ms in the air   {r['clearance'] * 100:.1f} cm clearance", "#a7b9ce", FONT, anchor="lm")
                    draw.text((1260, 28), f"{t:.2f} s" + ("" if speed == 1 else "   quarter speed"), "#ffb468", FONT, anchor="rm")
                    video.send(frame.tobytes())
    video.close()
    print(a.out)


if __name__ == "__main__":
    main()
