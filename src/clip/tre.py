"""CJ body and foot references plus an independent slow-motion foot track."""
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

ROOT = Path("runs/m5")
# Reviewed distinct picture numbers. Tail strike, front catch, rear catch, wheels down.
# Strikes and catches are bracketed by adjacent pictures, not sub-frame measurements.
EVENTS = {"cj1": (3, 12, 15, 14), "cj2": (6, 15, 17, 17)}
# Near axle centres at setup and first settled landing in the 900 x 652 image.
AXLES = {"cj1": [[519, 430], [618, 439], [537, 465], [634, 449]],
         "cj2": [[345, 440], [443, 451], [419, 475], [532, 469]]}
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def smooth(t, data, grid, sigma):
    # Local linear regression keeps endpoints and does not pin velocity to zero at the pop.
    dt = t[None, :] - grid[:, None]
    w = np.exp(-.5 * (dt / sigma) ** 2)
    a, b, c = [(w * dt**i).sum(1, keepdims=True) for i in range(3)]
    weights = w * (c - b * dt) / (a * c - b * b)
    return (weights @ data.reshape(len(t), -1)).reshape(len(grid), *data.shape[1:])


def clean_feet(z, blind):
    # COCO WholeBody order: L/R ankle, then big toe, little toe and heel per foot.
    feet, t = z["feet"], z["t"]
    xy = feet[..., :2].copy()
    valid = np.ones(xy.shape[:2], bool)
    valid[blind, 2:4] = False  # Nose covers the left toes during the flick.
    if len(t) > 100:
        baseline = median_filter(xy, (9, 1, 1))
        valid &= np.linalg.norm(xy - baseline, axis=-1) < 23
    for j in range(8):
        ok = valid[:, j]
        for k in range(2):
            xy[:, j, k] = np.interp(t, t[ok], xy[ok, j, k])
    return xy, valid


def extract(name):
    path = ROOT / name
    z, m = np.load(path / "features.npz"), np.load(path / "motion.npz")
    pop, front, rear, land = EVENTS[name]
    tau = np.load(path / "clock.npz")["tau"]
    t, grid = tau - tau[pop], np.arange(-tau[pop], tau[-1] - tau[pop], .005)
    kp, K = z["kp"], m["K"]
    feet, valid = clean_feet(z, pop)
    # Average the staggered GVHMR passes at each source picture. Use the fixed
    # camera gravity estimate and the line between the two rolling wheels for +X.
    joints = smooth(m["time"], m["joints"][:, :22], tau, .022)
    cam = Rotation.from_rotvec(m["orient"])
    world = Rotation.from_rotvec(m["world_orient"])
    up = (cam * world.inv()).apply([0, 1, 0]).mean(0)
    up /= np.linalg.norm(up)
    wheels = np.array(AXLES[name])
    rays = np.column_stack([wheels, np.ones(4)]) @ np.linalg.inv(K).T
    floor = rays / (-rays @ up)[:, None]
    x = floor[1] - floor[0]
    x /= np.linalg.norm(x)
    basis = np.stack([x, np.cross(up, x), up])
    ppm = np.linalg.norm(wheels[1] - wheels[0]) / .44
    # Refine the measured image plane, retain the model's uncertain depth.
    ids = [16, 17, 18, 19, 20, 21, 4, 5, 7, 8]
    obs = kp[:, [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]].copy()
    obs[:, -2:, :2] = .5 * (obs[:, -2:, :2] + feet[:, :2])
    projected = joints @ K.T
    projected = projected[..., :2] / projected[..., 2:]
    diff = obs[..., :2] - projected[:, ids]
    quality = np.clip((obs[..., 2] - .45) / .35, 0, 1)
    joints[:, ids, :2] += diff * quality[..., None] * joints[:, ids, 2:] / K[0, 0]
    J = (joints - joints[:, [1, 2]].mean(1, keepdims=True)) @ basis.T
    local = Rotation.from_rotvec(m["body_pose"].reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    G = [basis @ cam.as_matrix()]
    for j in range(1, 22):
        G.append(G[PARENT[j]] @ local[:, j - 1])
    U, _, V = np.linalg.svd(smooth(m["time"] - tau[pop], np.stack(G, 1), grid, .034))
    # Lift the heel-to-toe line with a 24 cm effective shoe length. The toes
    # face the camera in these clips. Depth and roll about this line are ambiguous.
    delta = (feet[:, [2, 5]] + feet[:, [3, 6]]) / 2 - feet[:, [4, 7]]
    v = delta * joints[:, [7, 8], 2:] / K[0, 0]
    ray = (joints[:, [7, 8]] / joints[:, [7, 8], 2:])
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    shoe = np.concatenate([v, np.zeros_like(v[..., :1])], axis=2)
    shoe -= ray * (shoe * ray).sum(2, keepdims=True)
    shoe -= ray * np.sqrt(np.maximum(.24**2 - (shoe**2).sum(2, keepdims=True), .025**2))
    direction = smooth(t, shoe @ basis.T, grid, .035)
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    # The floor anchors define a moving reference line. No rigid board fit in flight.
    mid = wheels.reshape(2, 2, 2).mean(1)
    phase = np.clip(tau / tau[rear], 0, 1)
    line = mid[0] + phase[:, None] * (mid[1] - mid[0])
    line += np.maximum(tau - tau[rear], 0)[:, None] * (mid[1] - mid[0]) / tau[rear]
    ankle = (obs[:, -2:, :2] - line[:, None]) * [1, -1] / ppm
    hip = ankle.mean(1) - J[:, [7, 8]].mean(1)[:, [0, 2]]
    fit = smooth(t, J, grid, .032)
    np.savez_compressed(path / "human.npz", time=grid, joints=fit, rot=U @ V,
                        shoe_dir=direction, hip=smooth(t, hip, grid, .04),
                        events=t[[pop, front, rear, land]], event_names=["pop", "front", "rear", "land"],
                        source_time=z["t"], picture_time=t, landmarks=feet, visible=valid,
                        kp=kp, raw_projection=projected, pixels_per_m=ppm, camera_basis=basis)
    n = slice(pop, land)
    spread = np.linalg.norm(feet[:, 0] - feet[:, 1], axis=-1)
    print(name, "pictures", len(t), "events (s)", t[[pop, front, rear, land]].round(3),
          "peak ankle spacing / setup", round(spread[n].max() / spread[0], 2))
    for group, a, b in [("arms", 0, 6), ("ankles", 8, 10)]:
        err = np.linalg.norm(diff[:, a:b], axis=-1)
        print(group, "raw GVHMR reprojection median, p90 (px)", np.percentile(err, [50, 90]).round(1))
    print("ankle detector disagreement median, p90 (px)",
          np.percentile(np.linalg.norm(kp[:, 15:17, :2] - feet[:, :2], axis=-1), [50, 90]).round(1))


def slow():
    z = np.load(ROOT / "slow/pose.npz")
    t = z["t"]
    feet, valid = clean_feet(z, (t > 4.65) & (t < 6.05))
    xy = gaussian_filter1d(feet, 2, axis=0)
    print("slow", len(t), "pictures, masked observations", (~valid).sum(0))
    np.savez_compressed(ROOT / "slow/feet.npz", source_time=t, landmarks=xy,
                        visible=valid, scores=z["feet"][..., 2], knees=z["knees"])
    # Show every distinct picture at the source video's apparent 30 fps cadence.
    video = cv2.VideoCapture(str(ROOT / "slow/source.mov"))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1520x1304",
           "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "19", str(ROOT / "slow/feet.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as out:
        for i, stamp in enumerate(t):
            while True:
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError("Missing slow-motion source frame")
                if video.get(cv2.CAP_PROP_POS_MSEC) >= stamp * 1000 - .1:
                    break
            for j, point in enumerate(np.rint(xy[i]).astype(int)):
                if valid[i, j]:
                    color = (108, 184, 255) if j < 2 else (197, 231, 92)
                    cv2.circle(frame, point, 10, (16, 20, 24), 5, cv2.LINE_AA)
                    cv2.circle(frame, point, 10, color, 3, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (1520, 58), (35, 21, 11), -1)
            cv2.putText(frame, f"Slow motion    /    {stamp:05.2f} s      |      Ankle in gold     Heel and toes in mint",
                        (24, 39), 0, .9, (248, 244, 240), 2, cv2.LINE_AA)
            out.stdin.write(frame.tobytes())
    video.release()
    if out.returncode:
        raise RuntimeError("Foot review encoding failed")


if __name__ == "__main__":
    for clip in EVENTS:
        extract(clip)
    slow()
    with np.load(ROOT / "cj2/human.npz") as cj:
        np.savez_compressed("assets/human_tre.npz", **{
            k: cj[k].astype(np.float32) if k in ("joints", "rot", "shoe_dir") else cj[k] for k in cj.files})
