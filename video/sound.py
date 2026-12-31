"""Add sound to a drawn film. Every sound is placed by something the simulation recorded: wheels rolling, the tail hitting the ground, feet
and wheels coming back down, and bodies landing. Slow motion lowers and stretches them. No samples or music, so nothing needs a licence.

  python video/sound.py draft [fps]       # Needs video/out/draft.json and its frames, from render.mjs. Writes video/out/draft.mp4."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

OUT, SR = Path("video/out"), 48000
rng = np.random.default_rng(3)


def band(x, lo, hi):
    f = np.fft.rfft(x)
    k = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(f * np.exp(-(np.maximum(0, lo - k) / (.35 * lo)) ** 2 - (np.maximum(0, k - hi) / (.5 * hi)) ** 2), len(x))


def ring(tones, seconds, slow):
    t = np.arange(int(SR * seconds / slow)) / SR * slow
    return sum(a * np.exp(-t / d) * np.sin(2 * np.pi * f * t + p) for f, a, d, p in tones), t


def pop(slow):  # A maple tail on concrete: a crack, then the hollow deck.
    x, t = ring([(410, .5, .03, 0), (930, .8, .018, 1), (1720, .6, .011, 2), (2900, .35, .007, 0)], .22, slow)
    return 1.15 * (x + 1.3 * np.exp(-t / .004) * rng.normal(size=len(t)))


def land(slow):  # Four wheels and a deck with a rider on it.
    x, t = ring([(95, .9, .06, 0), (240, .6, .04, 1), (620, .4, .02, 2), (1350, .22, .012, 0)], .35, slow)
    return .95 * (x + .7 * np.exp(-t / .009) * rng.normal(size=len(t)))


def step(slow):  # Shoe on griptape.
    x, t = ring([(180, .4, .025, 0), (520, .3, .015, 1)], .12, slow)
    return .4 * (x + .5 * np.exp(-t / .01) * rng.normal(size=len(t)))


def slam(slow):  # Thirty-five kilograms of robot.
    x, t = ring([(62, 1.2, .09, 0), (118, .8, .06, 1), (330, .35, .03, 2), (780, .3, .05, 0), (1510, .2, .035, 1)], .6, slow)
    return 1.1 * (x + .55 * np.exp(-t / .03) * rng.normal(size=len(t)))


def main():
    name, fps = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "60"
    plan, clips = json.loads((OUT / f"{name}.json").read_text()), json.loads(Path("video/data/clips.json").read_text())
    total = plan[-1]["start"] + plan[-1]["seconds"]
    mix, noise = np.zeros(int(total * SR) + SR), rng.normal(size=int(total * SR) + SR)
    rolling = band(noise, 160, 1100) * 1.6 + band(noise, 2200, 5200) * .5
    rolling /= rolling.std()

    def put(x, at, gain):
        i = int(at * SR)
        n = min(len(x), len(mix) - i)
        mix[i:i + n] += gain * x[:n]
    for s in plan:
        f = clips.get(s.get("clip") or "")
        if s["name"] == "head":  # A soft tick for each pose the prediction draws.
            for when in (0, .09, .17, .25, .34, .44, .54, .64):
                put(step(1), s["start"] + float(np.interp(when, s["times"][:500], np.arange(500) / 200)), .16)
        if not f or not s["times"] or s.get("title") or s["name"] == "head":
            continue
        now, times = np.arange(len(s["times"])) / 200, np.array(s["times"])
        rate = np.clip(np.gradient(times, now), .02, 2)
        i0, i1 = int(s["start"] * SR), int((s["start"] + s["seconds"]) * SR)
        fine = np.interp(np.arange(i1 - i0) / SR, now, times)
        k = np.clip((fine * 50).astype(int), 0, len(f["speed"]) - 1)
        slow = np.interp(np.arange(i1 - i0) / SR, now, rate)
        down = np.convolve(np.array(f["rolling"], float), np.ones(2) / 2, "same")[k]
        loud = .055 * np.clip(np.abs(np.array(f["speed"])[k]) / 2, 0, 1.6) ** 1.2 * down * slow ** .6
        loud = np.convolve(loud, np.ones(480) / 480, "same")
        mix[i0:i1] += loud * rolling[i0:i1]
        crowd = 9 if s["name"] == "crowd" else 1  # Every row pops as it reaches the edge.
        for make, whens, gain in ((pop, f["tail"][:1], .5), (land, [f["land"]] if f["land"] else [], .55), (step, f["front"] + f["rear"], .18), (slam, f["body"][:3], .6)):
            for when in whens:
                hit = np.flatnonzero((times[:-1] < when) & (times[1:] >= when))
                for j in hit[:1]:
                    r = max(.25, float(rate[j]) ** .6)  # Slow motion, but not so deep that a pop turns to mud.
                    for c in range(crowd):
                        put(make(r) * (1 if crowd == 1 else .45), s["start"] + now[j] + (0 if crowd == 1 else rng.uniform(-.9, 1.6)), gain)
    # The yard answers from the school wall, faintly.
    tail = np.exp(-np.arange(int(.5 * SR)) / (.11 * SR)) * rng.normal(size=int(.5 * SR))
    tail[:int(.02 * SR)] = 0
    n = len(mix) + len(tail)
    wet = np.fft.irfft(np.fft.rfft(mix, n) * np.fft.rfft(tail / np.abs(tail).sum() * 9, n), n)[:len(mix)]
    mix = np.tanh(1.1 * (mix + .3 * wet))[:int(total * SR)]
    mix *= .9 / max(abs(mix).max(), 1e-6)
    with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-framerate", fps, "-i", str(OUT / f"{name}-frames/%05d.jpg"), "-i", str(OUT / f"{name}.wav"), "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(OUT / f"{name}.mp4")], check=True)
    print(f"{OUT}/{name}.mp4, {total:.1f} s, {(OUT / f'{name}.mp4').stat().st_size / 1e6:.1f} MB, loudest {abs(mix).max():.2f}")


if __name__ == "__main__":
    main()
