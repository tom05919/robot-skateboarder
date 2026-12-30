"""Keep the training record. For each saved policy, score the same fixed starts in ordinary MuJoCo, film the first one,
and store the numbers. Then rewrite the last table of TRAINING_LOG.md from everything stored.

  python -m src.train.record runs/m4/calm/policy_*.pt --run calm
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ..g1 import build
from .body import DT
from .evaluate import attempt

STORE = Path("runs/progress")  # Clips and numbers. Not in Git.
LOG, MARK = Path("TRAINING_LOG.md"), "<!-- Written by src.train.record. Do not edit below. -->"
SEED = 7000  # Every policy faces the same starts.
SIZE = (640, 360)
RULE = 2  # Which version of the scorer judged a row. The first one watched for 1 s and failed on single instants.


def film(path, q, lines):
    """Real time, one attempt."""
    m = build()
    m.vis.global_.offwidth, m.vis.global_.offheight = SIZE
    d, camera, font = mj.MjData(m), mj.MjvCamera(), ImageFont.load_default(size=17)
    camera.distance, camera.elevation, camera.azimuth = 2.6, -8, 100
    video = imageio_ffmpeg.write_frames(str(path), SIZE, fps=50, quality=7, macro_block_size=8)
    next(video)
    with mj.Renderer(m, height=SIZE[1], width=SIZE[0]) as renderer:
        for x in q:
            d.qpos[:] = x
            mj.mj_forward(m, d)
            camera.lookat[:] = [x[0], x[1], .6]
            renderer.update_scene(d, camera=camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            for i, text in enumerate(lines):
                draw.text((12, 10 + 22 * i), text, "#f2f6fa", font)
            video.send(frame.tobytes())
    video.close()


def job(args):
    path, seed, trick = args
    out, log = attempt(path, seed, trick=trick)
    raw = torch.load(path, map_location="cpu", weights_only=False)["ref"]
    raw = raw[trick] if isinstance(raw, list) else raw
    land = int(round(float(raw["t_land"]) / DT))
    # Shake: how fast the joints move in the last second, when the robot should be standing still on a rolling board.
    # It can be calm there and still shake before the ollie, so the half second before the crouch is kept too.
    v = log["qvel"][-50:]
    pop = int(round(float(raw["t_pop"]) / DT))
    out["shake_before"] = float(np.sqrt((log["qvel"][pop - 90:pop - 65, joints()] ** 2).mean())) if pop > 110 else None
    still_up = out["fell_at"] > len(log["qpos"]) * DT and len(log["qpos"]) - 50 > land + 10
    out["shake"] = float(np.sqrt((v[:, joints()] ** 2).mean())) if still_up else None
    return out, log["qpos"] if seed == SEED else None


def joints():
    m = build()
    return m.jnt_dofadr[[m.actuator(i).trnid[0] for i in range(m.nu)]]


def record(path, run, attempts, pool):
    """One row and one clip per trick. A policy that knows several gets the trick added to its run's name."""
    file = torch.load(path, map_location="cpu", weights_only=False)
    many = file["ref"] if isinstance(file["ref"], list) else [file["ref"]]
    for i, ref in enumerate(many):
        name = f"{run} {str(ref['trick']) if 'trick' in ref else 'ollie'}" if len(many) > 1 else run
        one(path, name, {**file, "ref": ref}, attempts, pool, i)


def one(path, run, file, attempts, pool, trick):
    rows = list(pool.map(job, [(str(path), SEED + i, trick) for i in range(attempts)]))
    results, shakes = [r for r, _ in rows], [r["shake"] for r, _ in rows if r["shake"] is not None]
    board = np.array(file["ref"]["board_pos"])[:, 2]
    row = {"run": run, "iteration": int(file["iteration"]), "rule": RULE, "minutes": round(float(file["minutes"]), 1), "algo": file["algo"], "attempts": attempts,
           "landed": sum(r["won"] for r in results), "still_up": sum(r["fell_at"] == np.inf for r in results),
           "strikes": sum(bool(r["strike"]) for r in results), "clearance_cm": round(100 * float(np.median([r["clearance"] for r in results])), 1),
           "airtime_ms": round(1000 * float(np.median([r["airtime"] for r in results]))), "target_rise_cm": round(100 * float(board.max() - board[0]), 1),
           "shake_rad_s": round(float(np.median(shakes)), 3) if shakes else None, "first_result": results[0]["result"]}
    early = [r["shake_before"] for r in results if r["shake_before"] is not None]
    row["shake_before_rad_s"] = round(float(np.median(early)), 3) if early else None
    row["clip"] = f"{run.replace(' ', '-')}_{row['iteration']:06d}.mp4"
    shake = "" if row["shake_rad_s"] is None else f"   shake {row['shake_rad_s']:.2f} rad/s"
    film(STORE / row["clip"], rows[0][1], [f"{run}, iteration {row['iteration']}", f"landed {row['landed']} of {attempts}{shake}", f"this one: {row['first_result']}"])
    with open(STORE / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def table():
    rows = {(r["run"], r["iteration"]): r for r in map(json.loads, open(STORE / "checkpoints.jsonl"))}  # A rescored policy replaces its old row.
    out = ["| Run | Iteration | Rule | Landed | Never fell | Tail strikes | Clearance | Shake | Clip |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows.values():
        n, shake = r["attempts"], "fell" if r["shake_rad_s"] is None else f"{r['shake_rad_s']:.2f}"
        out.append(f"| {r['run']} | {r['iteration']} | {r.get('rule', 1)} | {r['landed']}/{n} | {r['still_up']}/{n} | {r['strikes']}/{n} | {r['clearance_cm']} cm | {shake} | `{r['clip']}` |")
    text = LOG.read_text()
    LOG.write_text(text[:text.index(MARK)] + MARK + "\n\n" + "\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--run", required=True)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for path in a.policies:
            record(Path(path), a.run, a.attempts, pool)
    table()


if __name__ == "__main__":
    main()
