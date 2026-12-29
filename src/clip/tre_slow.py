"""Track the feet in the cropped slow-motion recording. No full-body reconstruction."""
from pathlib import Path

import cv2
import numpy as np
from rtmlib import RTMPose


def main():
    dest = Path("runs/m5/slow")
    video = cv2.VideoCapture(str(dest / "source.mov"))
    model = next((Path.home() / ".cache/rtmlib/hub/checkpoints").glob("rtmw-dw-x-l*384x288*.onnx"))
    pose = RTMPose(str(model), model_input_size=(288, 384), backend="onnxruntime", device="cpu")
    times, feet, knees = [], [], []
    last = None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > 23.5:
            break
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)
        if last is not None and cv2.absdiff(gray, last).mean() < .18:
            continue
        last = gray
        # Keep a fixed box around both legs, with space above the crop for the missing torso.
        xy, score = pose(frame, bboxes=[[245, -700, 1275, 1210]])
        points = np.column_stack([xy[0], score[0]])
        times.append(t)
        feet.append(points[15:23])
        knees.append(points[13:15])
        if len(times) % 100 == 0:
            print(len(times), t, flush=True)
    video.release()
    np.savez(dest / "pose.npz", t=times, feet=feet, knees=knees, size=[1520, 1304])
    print(len(times), "pictures, average foot scores", np.mean(feet, axis=0)[:, 2].round(2))


if __name__ == "__main__":
    main()
