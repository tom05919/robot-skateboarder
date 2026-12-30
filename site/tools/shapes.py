"""Export every visible shape and the joint tree, for tools/shapes.mjs to simplify.  .venv/bin/python site/tools/shapes.py"""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from src.g1 import build  # noqa: E402

OUT = Path("site/.cache")
STAIN, GRIP, MAPLE, METAL, STEEL, WHEEL, SHELL, DARK, RUBBER, PRINT = range(10)  # Paints. The site decides their colors, except the print's.
PAINT = {"print": PRINT, "grip": GRIP, "alloy": METAL, "steel": STEEL, "urethane": WHEEL, "g1_silver": SHELL, "g1_black": DARK}


def cylinder(radius, half, capsule, sides=20):
    """Triangles of a MuJoCo cylinder. A capsule is drawn as one with round caps left out, because only the trucks use them."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    half += radius * .6 if capsule else 0
    ring = np.stack((radius * np.cos(a), radius * np.sin(a)), 1)
    v = np.vstack((np.c_[ring, np.full(sides, -half)], np.c_[ring, np.full(sides, half)], [[0, 0, -half], [0, 0, half]]))
    i, j = np.arange(sides), (np.arange(sides) + 1) % sides
    return v, np.vstack((np.c_[i, j, j + sides], np.c_[i, j + sides, i + sides], np.c_[j, i, np.full(sides, 2 * sides)], np.c_[i + sides, j + sides, np.full(sides, 2 * sides + 1)]))


def box(size):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    return v, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def main():
    m = build()
    OUT.mkdir(exist_ok=True)
    data, parts = bytearray(), []
    for g in range(m.ngeom):
        shown = m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        material = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
        color = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if m.geom_bodyid[g] == 0 or color[3] == 0 or (not shown and m.geom_group[g] >= 3):
            continue
        kind = mj.mjtGeom(m.geom_type[g])
        mesh = m.mesh(m.geom_dataid[g]).name if kind == mj.mjtGeom.mjGEOM_MESH else ""
        if mesh:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            v, f = box(m.geom_size[g])
        else:
            v, f = cylinder(m.geom_size[g][0], m.geom_size[g][1], kind == mj.mjtGeom.mjGEOM_CAPSULE)
        R = np.empty(9)
        mj.mju_quat2Mat(R, m.geom_quat[g])
        v = np.asarray(v) @ R.reshape(3, 3).T + m.geom_pos[g]
        paint = STAIN if mesh == "ply" else MAPLE if mesh == "maple" else PAINT.get(material, RUBBER)
        parts.append({"body": int(m.geom_bodyid[g]), "paint": paint, "mesh": mesh, "v": [len(data), len(v)]})
        data += v.astype(np.float32).tobytes()
        if paint == PRINT:  # The owner's own board, a pro model by April. Keep only the part of the picture that shows.
            i = m.geom_dataid[g]
            uv = m.mesh_texcoord[m.mesh_texcoordadr[i]:m.mesh_texcoordadr[i] + m.mesh_texcoordnum[i]]
            assert (m.mesh_facetexcoord[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]] == f).all() and len(uv) == len(v)
            low, high = uv.min(0), uv.max(0)
            parts[-1]["uv"] = [len(data), len(uv)]
            data += ((uv - low) / (high - low)).astype(np.float32).tobytes()
            art = Image.open("assets/april-yuto-fuji.png").convert("RGB")
            w, h = art.size
            art.crop((int(low[0] * w), int(low[1] * h), int(np.ceil(high[0] * w)), int(np.ceil(high[1] * h)))).save("site/public/data/deck.webp", quality=90)
        parts[-1]["f"] = [len(data), len(f)]
        data += np.asarray(f, np.uint32).tobytes()
    board = m.body("board").id
    tree = []
    for b in range(m.nbody):
        joints = [{"type": int(m.jnt_type[j]), "axis": m.jnt_axis[j].round(6).tolist(), "at": m.jnt_pos[j].round(6).tolist(), "q": int(m.jnt_qposadr[j])}
                  for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
        tree.append({"name": m.body(b).name.removeprefix("g1_"), "parent": int(m.body_parentid[b]), "pos": m.body_pos[b].round(6).tolist(), "quat": m.body_quat[b].round(7).tolist(),
                     "joints": joints, "board": bool(m.body_rootid[b] == board)})
    (OUT / "raw.bin").write_bytes(data)
    (OUT / "raw.json").write_text(json.dumps({"parts": parts, "tree": tree}))
    # A pose and where its bodies are, so the site's own joint math can be checked.
    q = np.load("runs/m5/ref/tre_stand.npz")["qpos"][100]
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    (OUT / "check.json").write_text(json.dumps({"q": q.tolist(), "pos": d.xpos.tolist(), "quat": d.xquat.tolist()}))
    print(len(parts), "shapes,", sum(p["f"][1] for p in parts), "triangles")


if __name__ == "__main__":
    main()
