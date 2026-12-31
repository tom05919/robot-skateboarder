"""Pack the physics, the policy and a few recorded starts into small files for the website.

  .venv/bin/python site/tools/pack.py runs/m5/crowd/final_policy.npz

The physics is the project's own model without the shapes that are only for looks. This also checks that leaving them out changes nothing."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, ".")
from src import stairs  # noqa: E402
from src.g1 import build  # noqa: E402

stairs.LONG = 60.  # A longer run-up than in training, so the robot can roll around on the platform while nobody presses anything.

OUT = Path("site/public/data")


def physics():
    """Build the model exactly as the project does, but delete shapes that touch nothing."""
    full, compile_ = build(stairs=True), mj.MjSpec.compile

    def bare(spec, *a):
        for geom in list(spec.geoms):
            if geom.contype == 0 and geom.conaffinity == 0:
                spec.delete(geom)
        used = {g.meshname for g in spec.geoms if g.meshname}
        for mesh in list(spec.meshes):
            if mesh.name not in used:
                spec.delete(mesh)
        for things in (spec.materials, spec.textures):
            for x in list(things):
                spec.delete(x)
        for geom in spec.geoms:
            geom.material = ""
        return compile_(spec, *a)
    mj.MjSpec.compile = bare
    small = build(stairs=True)
    mj.MjSpec.compile = compile_
    return full, small


def same(full, small, q, v, ctrl):
    """Step both models with the same commands and return the largest difference in pose."""
    a, b = mj.MjData(full), mj.MjData(small)
    for d in (a, b):
        d.qpos[:], d.qvel[:] = q, v
    worst = 0.
    for u in ctrl:
        for m, d in ((full, a), (small, b)):
            d.ctrl[:] = u
            mj.mj_step(m, d, nstep=32)
        worst = max(worst, float(abs(a.qpos - b.qpos).max()))
    return worst


def main():
    z = dict(np.load(sys.argv[1]))
    OUT.mkdir(parents=True, exist_ok=True)
    full, small = physics()
    act = z["q0"] + z["alpha"] * z["tre flip.act"]
    print(f"physics: {full.ngeom} shapes to {small.ngeom}, mass {full.body_mass.sum():.4f} and {small.body_mass.sum():.4f} kg, largest pose difference over a tre flip "
          f"{same(full, small, z['tre flip.start_q'], z['tre flip.start_v'], act):.2e}")
    mj.mj_saveModel(small, str(OUT / "physics.mjb"), None)
    file, home = OUT / "physics.mjb", str(Path.cwd()).encode()  # MuJoCo stores where the model was built, which is nobody else's business.
    file.write_bytes(file.read_bytes().replace(home, b"." * len(home)))
    assert b"/Users" not in file.read_bytes() and mj.MjModel.from_binary_path(str(file)).nq == small.nq
    data, index = bytearray(), {}

    def put(name, x, kind):
        x = np.asarray(x).astype({"f4": np.float32, "f2": np.float16}[kind])
        while len(data) % 4:
            data.append(0)
        index[name] = {"at": len(data), "shape": list(x.shape), "type": kind}
        data.extend(x.tobytes())
    for k in z:
        if k.startswith("w.") and not k.endswith("count"):
            put(k, z[k], "f4")
    for k in ("q0", "alpha", "lo", "hi"):
        put(k, z[k], "f4")
    tricks = [str(t) for t in z["tricks"]]
    for t in tricks:
        put(f"{t}.goal", z[f"{t}.goal"], "f2")
        put(f"{t}.act", z[f"{t}.act"], "f4")
        put(f"{t}.starts_q", np.vstack((z[f"{t}.start_q"][None], z[f"{t}.starts_q"][:24])), "f4")
        put(f"{t}.starts_v", np.vstack((z[f"{t}.start_v"][None], z[f"{t}.starts_v"][:24])), "f4")
    facts = {"tricks": {t: {k: int(z[f"{t}.{k}"]) for k in ("wait", "hold", "pop", "land", "stairs")} | {"pop_x": float(z[f"{t}.pop_x"])} for t in tricks}, "hist": int(z["hist"]), "iteration": int(z["iteration"]), "arrays": index}
    (OUT / "policy.bin").write_bytes(data)
    (OUT / "policy.json").write_text(json.dumps(facts))
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name} {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
