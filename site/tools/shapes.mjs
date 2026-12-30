// Simplify the shapes from tools/shapes.py and pack them, one mesh for each body and paint.  npm run shapes
import fs from "fs";
import { BufferAttribute, BufferGeometry } from "three";
import { mergeVertices, toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";
import { MeshoptSimplifier } from "meshoptimizer";
import { kinematics } from "../src/body.js";

await MeshoptSimplifier.ready;
const raw = fs.readFileSync(".cache/raw.bin"), { parts, tree } = JSON.parse(fs.readFileSync(".cache/raw.json"));
const bytes = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), groups = new Map();
let before = 0, after = 0;
for (const p of parts) {
  const v = new Float32Array(bytes, p.v[0], p.v[1] * 3);
  let f = new Uint32Array(bytes, p.f[0], p.f[1] * 3);
  before += p.f[1];
  if (p.f[1] > 400 && !p.uv) {
    const keep = p.mesh.startsWith("g1_") ? Math.max(500, Math.round(30 * Math.sqrt(p.f[1]) / 3)) : 1200;
    f = MeshoptSimplifier.simplify(f, v, 3, Math.min(f.length, keep * 3), 0.02, ["LockBorder"].filter(() => false))[0];
  }
  after += f.length / 3;
  const g = new BufferGeometry().setAttribute("position", new BufferAttribute(v, 3)).setIndex(new BufferAttribute(new Uint32Array(f), 1));
  if (p.uv) g.setAttribute("uv", new BufferAttribute(new Float32Array(bytes, p.uv[0], p.uv[1] * 2), 2));
  const smooth = mergeVertices(toCreasedNormals(g, 0.6), 1e-5), key = `${p.body}:${p.paint}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(smooth);
}
const out = [], meshes = [];
let at = 0;
const put = (x) => {
  const b = Buffer.from(x.buffer, x.byteOffset, x.byteLength), pad = (4 - (b.length % 4)) % 4, start = at;
  out.push(b, Buffer.alloc(pad));
  at += b.length + pad;
  return start;
};
for (const [key, list] of groups) {
  const [body, paint] = key.split(":").map(Number), n = list.reduce((s, g) => s + g.attributes.position.count, 0);
  const pos = new Int16Array(n * 3), nor = new Int8Array(n * 4), uv = list[0].attributes.uv && new Uint16Array(n * 2), index = [];
  let half = 0, base = 0;
  for (const g of list) for (const x of g.attributes.position.array) half = Math.max(half, Math.abs(x));
  for (const g of list) {
    const P = g.attributes.position, N = g.attributes.normal;
    for (let i = 0; i < P.count; i++)
      for (let k = 0; k < 3; k++) {
        pos[3 * (base + i) + k] = Math.round((P.array[3 * i + k] / half) * 32767);
        nor[4 * (base + i) + k] = Math.round(N.array[3 * i + k] * 127);
      }
    if (uv) g.attributes.uv.array.forEach((x, i) => (uv[2 * base + i] = Math.round(x * 65535)));
    for (const i of g.index.array) index.push(base + i);
    base += P.count;
  }
  if (n > 65535) throw new Error("too many corners for one mesh");
  meshes.push({ body, paint, scale: half, corners: n, pos: put(pos), nor: put(nor), ...(uv && { uv: put(uv) }), index: put(new Uint16Array(index)), count: index.length });
}
fs.writeFileSync("public/data/shapes.bin", Buffer.concat(out));
fs.writeFileSync("public/data/shapes.json", JSON.stringify({ meshes, tree }));
console.log(`${before} triangles to ${after}, ${meshes.length} meshes, ${(at / 1e6).toFixed(2)} MB`);
const check = JSON.parse(fs.readFileSync(".cache/check.json")), { pos, quat } = kinematics(tree, check.q);
let worst = 0;
check.pos.forEach((p, b) => p.forEach((x, k) => (worst = Math.max(worst, Math.abs(x - pos[3 * b + k])))));
let turn = 0;
check.quat.forEach((p, b) => (turn = Math.max(turn, 1 - Math.abs(p.reduce((s, x, k) => s + x * quat[4 * b + k], 0)))));
console.log("joint math against MuJoCo: position", worst.toExponential(1), "m, rotation", turn.toExponential(1));
if (worst > 1e-5 || turn > 1e-6) throw new Error("The site's joint math is wrong");
