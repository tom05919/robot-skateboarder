"""Step 1. Per-picture skater box, 2D joints and image features for one clip. Runs on a Mac GPU."""
import os, subprocess, sys
import numpy as np
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/m3")
ROOT = os.path.normpath(ROOT)
sys.path[:0] = [ROOT + "/GVHMR", ROOT + "/pytorch3d"]
os.chdir(ROOT + "/GVHMR")
import types, pytorch3d
pytorch3d._C = sys.modules["pytorch3d._C"] = types.ModuleType("_C")  # Compiled GPU helpers. Unused here.
pytorch3d._C.__file__ = "stub"; pytorch3d._C.__getattr__ = lambda name: 0 if name.isupper() else (lambda *a, **k: None)
import torch, cv2
DEV = torch.device("mps")
torch.Tensor.cuda = lambda self, *a, **k: self.to(DEV)
torch.cuda.synchronize = torch.cuda.empty_cache = lambda *a, **k: None
torch.nn.Module.cuda = lambda self, *a, **k: self.to(DEV)

clip, start, stop, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
w0, h0 = map(int, subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=p=0:s=x",clip],capture_output=True,text=True).stdout.strip().split("x"))
W, H = w0 // 4 * 2, h0 // 4 * 2  # Half size. The skater is still several hundred pixels tall.
info = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","frame=pts_time","-of","csv=p=0",clip],capture_output=True,text=True).stdout.split()
t = np.array([float(x.strip(",")) for x in info])
raw = subprocess.run(["ffmpeg","-v","error","-i",clip,"-fps_mode","passthrough","-vf",f"scale={W}:{H}","-frames:v",str(int((t < stop).sum())),"-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); t = t[:len(F)]
# Screen recordings repeat pictures. Keep each distinct one once, with the time it first appeared.
band = F[:, H//20:int(H*.86)].astype(np.int16)  # Leave out the player's progress bar.
change = np.array([9.] + [np.abs(band[i] - band[i-1]).mean() for i in range(1, len(F))])
keep = (change > .25) & (t >= start)
F, t = F[keep].copy(), t[keep]
print("distinct pictures", len(F), "from", t[0], "to", t[-1], flush=True)

from ultralytics import YOLO
yolo = YOLO("inputs/checkpoints/yolo/yolov8x.pt"); boxes = []; last = None
def overlap(p, q):
    w = np.clip(np.minimum(p[2:], q[2:]) - np.maximum(p[:2], q[:2]), 0, None).prod()
    return w / ((p[2:]-p[:2]).prod() + (q[2:]-q[:2]).prod() - w)
for f in F:
    r = yolo.predict(f[..., ::-1], classes=0, conf=.3, verbose=False, device="mps")[0].boxes
    B, c = r.xyxy.cpu().numpy(), r.conf.cpu().numpy()
    # Follow one skater, even when bystanders walk past.
    score = c if last is None else c * np.array([overlap(b, last) for b in B]) if len(B) else c
    if len(B) and score.max() > .05:
        last = B[score.argmax()]; boxes.append(last)
    else:
        boxes.append(np.full(4, np.nan))
boxes = np.array(boxes); print("pictures with no skater found", int(np.isnan(boxes[:, 0]).sum()), flush=True)
i = np.arange(len(F))
for k in range(4):
    ok = ~np.isnan(boxes[:, k]); boxes[:, k] = np.interp(i, i[ok], boxes[ok, k])
smooth = np.array([[np.median(boxes[max(0, a-2):a+3, k]) for k in range(4)] for a in i])
del yolo; torch.mps.empty_cache()

from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
from hmr4d.utils.preproc.vitfeat_extractor import get_batch, Extractor
from hmr4d.utils.preproc.vitpose import VitPoseExtractor
import pytorch_lightning as pl
pl.LightningModule.cuda = lambda self, *a, **k: self.to(DEV)  # It has its own version of this call.
xys = get_bbx_xys_from_xyxy(torch.tensor(smooth).float(), base_enlarge=1.2).float()
imgs, xys = get_batch(F, xys, img_ds=1.0, path_type="np"); imgs, xys = imgs.float(), xys.float()
stage = out.replace(".npz", "-joints.npy")
if os.path.exists(stage):
    kp = torch.from_numpy(np.load(stage))
else:
    kp = VitPoseExtractor().extract(imgs, xys); torch.mps.empty_cache(); np.save(stage, kp.numpy())
print("2D joints done", flush=True)
feat = Extractor().extract_video_features(imgs, xys); print("features done", flush=True)
from rtmlib import RTMPose  # Heels and toes, which the 17-joint model lacks.
whole = RTMPose("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip", model_input_size=(288, 384), backend="onnxruntime", device="cpu")
feet = []
for f, b in zip(F, smooth):
    q, c = whole(f[..., ::-1], bboxes=[b]); feet.append(np.concatenate([q[0, 15:23], c[0, 15:23, None]], -1))
feet = np.array(feet); print("heels and toes done, confidence", feet[..., 2].mean(0).round(2), flush=True)
np.savez(out, feet=feet, t=t, boxes=boxes, xys=xys.numpy(), kp=kp.numpy(), feat=feat.numpy(), size=[W, H]); print("SAVED", out)
