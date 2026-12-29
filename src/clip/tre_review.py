"""Silent, phase-aligned footage and MuJoCo IK playback. Run in the main environment."""
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("runs/m5")
MINT, AMBER, WHITE = "#5ce7c5", "#ffb86c", "#edf4fb"
LABEL = ImageFont.load_default(size=21)


def clip(name, clock):
    path = ROOT / name
    slow = name == "slow"
    z = dict(np.load(path / ("feet.npz" if slow else "human.npz")))
    source = path / "source.mov"
    pts = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "frame=pts_time", "-of", "csv=p=0", source], text=True)
    pts = np.array([float(x.strip(",")) for x in pts.split()])
    # The close-up is a different attempt. Match visual events, not a guessed recording speed.
    sample = np.interp(clock, [-.13, 0, .375, .458, .57], [0, 5.1, 17.7, 20.6, 23.4]) if slow else clock
    tm = z["source_time" if slow else "picture_time"]
    ids = np.abs(sample[:, None] - tm).argmin(1)
    frames = np.abs(z["source_time"][ids, None] - pts).argmin(1)
    w, h = z.get("size", (760 if slow else 900, 652))
    keep = set(frames)
    cmd = ["ffmpeg", "-loglevel", "error", "-i", source, "-vf", f"scale={w}:{h}", "-frames:v", str(max(keep)+1),
           "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    images = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for k in range(max(keep) + 1):
            data = proc.stdout.read(w*h*3)
            if k in keep:
                images[k] = Image.frombytes("RGB", (w, h), data)
    if proc.returncode:
        raise RuntimeError(source)

    def at(i):
        j = ids[i]
        im = images[frames[i]]
        feet = z["landmarks"][j] / (2 if slow else 1)
        center = feet[:2].mean(0)
        width = 600 if slow else 354
        left = int(np.clip(center[0] - width/2, 0, w-width))
        top = int(np.clip(center[1] - .14*width, 0, h-width/2))
        patch = im.crop((left, top, left+width, top+width//2)).resize((520, 260))
        draw = ImageDraw.Draw(patch)
        for k, (x, y) in enumerate((feet - [left, top]) * (520 / width)):
            if z["visible"][j, k]:
                color = AMBER if k < 2 else MINT
                draw.ellipse((x-4, y-4, x+4, y+4), color, "#092533", 1)
        if clock[i] < (-.13 if slow else tm[0] - .005) or clock[i] > (.57 if slow else tm[-1]):
            patch = Image.new("RGB", patch.size, "#162334")
            ImageDraw.Draw(patch).text((260, 130), "Outside this clip", "#afbfce", LABEL, anchor="mm")
        if name != "cj2":
            return patch
        pts2d = z["kp"][j]
        body = im.copy()
        draw = ImageDraw.Draw(body)
        for chain in ([9, 7, 5, 6, 8, 10], [5, 11, 12, 6], [11, 13, 15], [12, 14, 16]):
            for a, b in zip(chain, chain[1:]):
                if min(pts2d[a, 2], pts2d[b, 2]) > .5:
                    draw.line([tuple(pts2d[a, :2]), tuple(pts2d[b, :2])], MINT, 2)
        for x, y, score in pts2d[5:]:
            if score > .5:
                draw.ellipse((x-4, y-4, x+4, y+4), AMBER, "#2b1c16", 1)
        left = int(np.clip(center[0] - 396, 0, w-792))
        return body.crop((left, 0, left+792, 548)), patch
    return at


def main():
    from src.g1 import build
    r = dict(np.load("assets/tre.npz"))
    m = build()
    d, cam = mj.MjData(m), mj.MjvCamera()
    root = m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]
    adr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    cam.azimuth, cam.elevation, cam.distance = 104, -13, 2.09
    # 5x slower than CJ2. Interpolate the robot preview at the same trick phase.
    clock = np.arange(-38, 137) / 150
    cj, other, slow = [clip(name, clock) for name in ("cj2", "cj1", "slow")]
    v = imageio_ffmpeg.write_frames(str(ROOT / "review.mp4"), (1600, 960), fps=30, quality=8)
    next(v)
    with mj.Renderer(m, height=548, width=792) as ren:
        for i, s in enumerate(clock):
            k = np.interp(s, r["human_time"], np.arange(len(r["human_time"])))
            j, f = int(k), k % 1
            def blend(key):
                return r[key][j] * (1-f) + r[key][j+1] * f
            d.qpos[root:root+3], d.qpos[root+3:root+7], d.qpos[adr] = blend("root_pos"), blend("root_quat"), blend("joint_pos")
            if r["support_valid"][j] and f < 1e-6:
                d.qpos[:7] = r["support_pose"][j]
            elif r["support_valid"][j] and r["support_valid"][j+1]:
                d.qpos[:7] = blend("support_pose")
            else:
                d.qpos[:3] = [0, 0, -10]
            mj.mj_normalizeQuat(m, d.qpos)
            mj.mj_forward(m, d)
            cam.lookat[:] = [k/50*r["speed"] - .26, 0, .75]
            ren.update_scene(d, camera=cam)
            frame = Image.new("RGB", (1600, 960), "#0b1523")
            text = ImageDraw.Draw(frame).text
            body, patch = cj(i)
            frame.paste(body, (4, 52))
            frame.paste(Image.fromarray(ren.render()), (804, 52))
            text((18, 27), "CJ2    /    Body tracking     ·     1/5 speed", WHITE, LABEL, anchor="lm")
            text((778, 27), f"{s:+.2f} s from pop", AMBER, LABEL, anchor="rm")
            text((820, 27), "G1    /    Pose reference     ·     Airborne deck omitted", WHITE, LABEL, anchor="lm")
            for x, label, pic in [(10, "CJ2    /    Main take", patch), (540, "CJ1    /    Second take", other(i)),
                                  (1070, "Slow motion    /    Aligned by event", slow(i))]:
                text((x+4, 627), label, WHITE, LABEL, anchor="lm")
                frame.paste(pic, (x, 652))
            text((18, 936), "Ankles", AMBER, LABEL, anchor="lm")
            text((120, 936), "Heels and toes", MINT, LABEL, anchor="lm")
            text((1580, 936), "Hidden points left blank     /     Kinematic replay only", "#b9cadd", LABEL, anchor="rm")
            if i in (16, 38, 63, 94, 110, 130):
                frame.save(ROOT / f"frame{i}.jpg", quality=92)
            v.send(frame.tobytes())
    v.close()


if __name__ == "__main__":
    main()
