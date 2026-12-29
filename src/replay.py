"""Render the M1 deck, steering and contact experiments."""

import argparse
from contextlib import ExitStack, closing
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .board import LEANS, OUTPUT, RATES, angles, load_rail, setup, simulate, steering


HZ = RATES[0]
FPS = 40
STEPS = 7 * HZ // 10  # Show the first 700 ms at one tenth speed.
SIZE = (1280, 1040)
WHITE, MUTED, GRID = "#f2f6fa", "#a7b9ce", "#304359"
CYAN, AMBER = "#54ded3", "#ffb468"
LABEL = ImageFont.load_default(size=21)
VALUE = ImageFont.load_default(size=28)


def timeline(t):
    canvas = Image.new("RGB", SIZE, "#101c2c")
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 36), "Tail strike", WHITE, VALUE, anchor="lm")
    draw.text((210, 36), f"Side view   /   {HZ:,} Hz   /   10x slow motion", MUTED, LABEL, anchor="lm")
    xs = np.linspace(270, 1230, STEPS + 1)
    for ms, x in zip(range(0, 701, 100), xs[::HZ // 10]):
        draw.line((x, 730, x, 988), GRID, 1)
        draw.text((x, 1012), f"{ms} ms", MUTED, LABEL, anchor="mm")

    pitch = np.degrees(t.pitch_rad)
    gap = t.clearance_m * 1000
    for label, y, values, color in (
        ("Pitch", 790, pitch * 1.2, CYAN),
        ("Gap", 836, gap * 15, AMBER),
    ):
        draw.text((36, y - 10), label, MUTED, LABEL, anchor="lm")
        draw.line((xs[0], y, xs[-1], y), GRID, 2)
        draw.line(list(zip(xs, y - values)), color, 3)

    # Each colored interval includes all contact samples, even between video frames.
    for row, (label, flags) in enumerate((
        ("Probe on tail", t.probe_tail),
        ("Tail on ground", t.tail_ground),
        ("Rear wheels", t.rear_left & t.rear_right),
        ("Front wheels", t.front_left & t.front_right),
    )):
        y = 887 + row * 29
        draw.text((36, y), label, WHITE, LABEL, anchor="lm")
        draw.line((xs[0], y, xs[-1], y), GRID, 12)
        edges = np.flatnonzero(np.diff(flags, prepend=0, append=0))
        for start, end in edges.reshape(-1, 2):
            draw.line((xs[start], y, xs[end], y), AMBER if row < 2 else CYAN, 12)
    return canvas, xs


def tail_strike():
    path = OUTPUT / "tail-strike.mp4"
    trace = simulate("pop", HZ)[:STEPS]
    base, xs = timeline(trace)
    model, data = setup("pop", HZ)
    video = imageio_ffmpeg.write_frames(str(path), SIZE, fps=FPS, quality=8)
    with closing(video), mj.Renderer(model, height=640, width=1280) as renderer:
        next(video)
        for i, sample in enumerate(trace):
            mj.mj_step1(model, data)
            if i % (HZ // (FPS * 10)) == 0:
                renderer.update_scene(data, camera="side")
                frame = base.copy()
                frame.paste(Image.fromarray(renderer.render()), (0, 72))
                draw = ImageDraw.Draw(frame)
                lift = 100 * (sample.nose_z_m - trace.nose_z_m[0])
                draw.text((990, 36), f"Nose lift  {lift:z.1f} cm", WHITE, LABEL, anchor="rm")
                draw.text((1240, 36), f"{sample.time_s*1000:.1f} ms", WHITE, VALUE, anchor="rm")
                draw.text((234, 780), f"{np.degrees(sample.pitch_rad):z.1f}°", CYAN, VALUE, anchor="rm")
                draw.text((234, 826), f"{sample.clearance_m*1000:z.2f} mm", AMBER, VALUE, anchor="rm")
                draw.line((xs[i], 724, xs[i], 988), WHITE, 3)
                video.send(frame.tobytes())
            mj.mj_step2(model, data)
    print(path)


def deck_views():
    model, data = setup("rest", HZ)
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.geomgroup[1] = 0  # See through the ground without changing contacts.
    views = Image.new("RGB", (768, 1152))
    with mj.Renderer(model, height=1152, width=384) as renderer:
        for i, camera in enumerate(("underside", "grip")):
            renderer.update_scene(data, camera=camera, scene_option=options)
            views.paste(Image.fromarray(renderer.render()), (i * 384, 0))
    views.save(OUTPUT / "board.png")


def lean_test():
    """Watch both axles from beneath the deck and the rear truck from a level camera."""
    path = OUTPUT / "steering.mp4"
    model, data = setup("lean_left", HZ)
    options = mj.MjvOption()
    options.geomgroup[1] = 0
    rear = mj.MjvCamera()
    mj.mjv_defaultCamera(rear)
    rear.distance, rear.elevation = .33, -3
    video = imageio_ffmpeg.write_frames(str(path), (1152, 944), fps=FPS, quality=8)
    with closing(video), mj.Renderer(model, height=400, width=1152) as renderer:
        next(video)
        for i in range(HZ):
            mj.mj_step1(model, data)
            load = load_rail(model, data, LEANS["lean_left"])
            if i % (HZ // (FPS * 5)) == 0:
                frame = Image.new("RGB", (1152, 944), "#101c2c")
                draw = ImageDraw.Draw(frame)
                _, roll, yaw = angles(data.body("board").xmat)
                rear.lookat[:] = data.body("rear_truck").xpos
                rear.lookat[2] = .062
                rear.azimuth = np.degrees(yaw)
                renderer.update_scene(data, camera=rear)
                frame.paste(Image.fromarray(renderer.render()), (0, 72))
                renderer.update_scene(data, camera="trucks", scene_option=options)
                frame.paste(Image.fromarray(renderer.render()), (0, 544))
                draw.text((34, 36), "Rear view", WHITE, VALUE, anchor="lm")
                draw.text((250, 36), f"Left load   {load:z.0f} N", AMBER, LABEL, anchor="lm")
                draw.text((590, 36), f"Deck roll   {np.degrees(roll):z.1f}°", CYAN, LABEL, anchor="lm")
                draw.text((1118, 36), f"{data.time*1000:.0f} ms", WHITE, VALUE, anchor="rm")
                for name, x in (("Rear", 260), ("Front", 890)):
                    angle = steering(data.body(name.lower() + "_truck"), yaw)
                    draw.text((x, 508), f"{name} steer   {np.degrees(angle):+z.2f}°", CYAN, VALUE, anchor="mm")
                video.send(frame.tobytes())
            mj.mj_step2(model, data)
    print(path)


def compare_strikes():
    """Keep camera, impact and simulation clock identical across the three runs."""
    path = OUTPUT / "truck-comparison.mp4"
    modes = ("loose", "sprung", "locked")
    trials = [setup("pop_left", HZ, mode) for mode in modes]
    video = imageio_ffmpeg.write_frames(str(path), (1024, 1040), fps=FPS, quality=8)
    stride = HZ // (FPS * 10)
    with closing(video), ExitStack() as stack:
        renderers = [stack.enter_context(mj.Renderer(m, height=320, width=640)) for m, _ in trials]
        next(video)
        for i in range(0, STEPS, stride):
            frame = Image.new("RGB", (1024, 1040), "#101c2c")
            draw = ImageDraw.Draw(frame)
            draw.text((30, 40), "Tail strike   /   40 mm left of center", WHITE, VALUE, anchor="lm")
            draw.text((990, 40), f"{i/HZ*1000:.1f} ms", WHITE, VALUE, anchor="rm")
            for row, (model, data) in enumerate(trials):
                y = 80 + row * 320
                mj.mj_step1(model, data)
                renderer = renderers[row]
                renderer.update_scene(data, camera="side")
                frame.paste(Image.fromarray(renderer.render()), (384, y))
                _, roll, yaw = angles(data.body("board").xmat)
                pivot = data.joint("rear_pivot").qpos[0] if modes[row] != "locked" else 0
                title = ("Loose", "Sprung (4x)", "Locked")[row]
                draw.text((30, y + 64), title, WHITE, VALUE, anchor="lm")
                for k, (label, value) in enumerate((("Rear pivot", pivot), ("Deck roll", roll), ("Heading", yaw))):
                    draw.text((30, y + 133 + 44*k), label, MUTED, LABEL, anchor="lm")
                    draw.text((345, y + 133 + 44*k), f"{np.degrees(value):+z.1f}°", CYAN, VALUE, anchor="rm")
                mj.mj_step2(model, data)
                mj.mj_step(model, data, nstep=stride - 1)
            video.send(frame.tobytes())
    print(path)


def rider_trials():
    """Half speed. A frozen pose, then the balance controller standing and rolling, both shoved toward the toes."""
    from .ride import HZ, SUBSTEPS, Rider

    path = Path("runs/m2/ride.mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    rider = Rider()
    m, torso = rider.model, rider.model.body("g1_torso_link").id
    m.vis.global_.offwidth, m.vis.global_.offheight = 480, 720
    trials = (("Frozen pose", "no shove", rider.frozen(), 0.), ("Balancing", "60 N shove at 0.5 s", rider.steady(), 0.),
              ("Balancing at 1 m/s", "60 N shove at 0.5 s", rider.steady(1.), 1.))
    states = [mj.MjData(m) for _ in trials]
    for d, (*_, speed) in zip(states, trials):
        rider.start(d, speed)
    camera = mj.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.6, -10, 125
    video = imageio_ffmpeg.write_frames(str(path), (1440, 800), fps=25, quality=8)
    with closing(video), mj.Renderer(m, height=720, width=480) as renderer:
        next(video)
        for tick in range(4 * HZ // SUBSTEPS):
            frame = Image.new("RGB", (1440, 800), "#101c2c")
            draw = ImageDraw.Draw(frame)
            for k, (d, (title, note, policy, _)) in enumerate(zip(states, trials)):
                camera.lookat[:] = [d.xpos[rider.board][0], d.xpos[rider.board][1], .62]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=camera)
                frame.paste(Image.fromarray(renderer.render()), (480 * k, 80))
                shoving = k > 0 and .5 <= d.time < .6
                draw.text((480 * k + 24, 28), title, WHITE, VALUE, anchor="lm")
                draw.text((480 * k + 24, 58), "SHOVE" if shoving else note, AMBER if shoving else MUTED, LABEL, anchor="lm")
                draw.text((480 * k + 456, 28), f"{d.time:.2f} s", WHITE, LABEL, anchor="rm")
                d.ctrl[:] = policy(d)
                d.xfrc_applied[torso, 1] = -60 if shoving else 0
                mj.mj_step(m, d, nstep=SUBSTEPS)
            video.send(frame.tobytes())
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("milestone", nargs="?", choices=("m1", "m2"), help="default is both")
    choice = parser.parse_args().milestone
    if choice != "m2":
        OUTPUT.mkdir(parents=True, exist_ok=True)
        deck_views()
        lean_test()
        tail_strike()
        compare_strikes()
    if choice != "m1":
        rider_trials()
