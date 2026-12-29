"""Step 2. Undo slow motion, run GVHMR at normal speed on staggered frame sets, and merge them."""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/m3")
ROOT = os.path.normpath(ROOT)
sys.path[:0] = [ROOT + "/GVHMR", ROOT + "/pytorch3d"]
os.chdir(ROOT + "/GVHMR")
import types, pytorch3d
pytorch3d._C = sys.modules["pytorch3d._C"] = types.ModuleType("_C")  # Compiled GPU helpers. Unused here.
pytorch3d._C.__file__ = "stub"; pytorch3d._C.__getattr__ = lambda name: 0 if name.isupper() else (lambda *a, **k: None)
import torch
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
import hydra
from hydra import initialize_config_module, compose
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # Importing it registers the model.
from hmr4d.utils.geo.hmr_cam import estimate_K
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.smplx_utils import make_smplx


def load():
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=["video_name=x", "static_cam=True"])
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    return model.eval()


def predict(model, z, pick):
    n = len(pick)
    w, h = z["size"]
    data = {"length": torch.tensor(n), "bbx_xys": torch.tensor(z["xys"][pick]), "kp2d": torch.tensor(z["kp"][pick]).float(),
            "K_fullimg": estimate_K(int(w), int(h)).repeat(n, 1, 1), "cam_angvel": compute_cam_angvel(torch.eye(3).repeat(n, 1, 1)),
            "f_imgseq": torch.tensor(z["feat"][pick])}
    return model.predict(data, static_cam=True)


if __name__ == "__main__":
    src, clock, out, phases = sys.argv[1], np.load(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    z = {k: v[int(clock["first"]):] if len(v) == len(clock["tau"]) else v for k, v in np.load(src).items()}
    tau = clock["tau"][int(clock["first"]):]
    model = load(); body = make_smplx("supermotion")
    T, runs = [], []
    for p in range(phases):
        want = np.arange(p / phases / 30, tau[-1], 1 / 30)
        pick = np.abs(tau[None] - want[:, None]).argmin(1)
        pred = predict(model, z, pick); T.append(want)
        with torch.no_grad():
            cam = {k: v.float() for k, v in pred["smpl_params_incam"].items()}
            world = {k: v.float() for k, v in pred["smpl_params_global"].items()}
            J = body(**cam).joints[:, :55]
        runs.append(dict(body_pose=cam["body_pose"].numpy(), betas=cam["betas"].numpy(), orient=cam["global_orient"].numpy(), transl=cam["transl"].numpy(),
                         world_orient=world["global_orient"].numpy(), world_transl=world["transl"].numpy(), joints=J.numpy(), pick=pick))
    order = np.argsort(np.concatenate(T))
    merged = {k: np.concatenate([r[k] for r in runs])[order] for k in runs[0]}
    np.savez(out, time=np.concatenate(T)[order], phase=np.concatenate([np.full(len(x), i) for i, x in enumerate(T)])[order],
             K=estimate_K(int(z["size"][0]), int(z["size"][1])).numpy(), tau=tau, clip_t=z["t"], size=z["size"], **merged)
    print("SAVED", out, "poses", len(order), "real length %.2f s" % tau[-1])
