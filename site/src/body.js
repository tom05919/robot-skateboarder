// Where every body is, from one pose. The same answer as MuJoCo's mj_kinematics, but usable before MuJoCo has loaded.
const mul = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];

const turn = (q, v) => {
  const [w, x, y, z] = q, a = 2 * (y * v[2] - z * v[1]), b = 2 * (z * v[0] - x * v[2]), c = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * a + y * c - z * b, v[1] + w * b + z * a - x * c, v[2] + w * c + x * b - y * a];
};

const FREE = 0, HINGE = 3;

export function kinematics(tree, q, pos = new Float64Array(tree.length * 3), quat = new Float64Array(tree.length * 4)) {
  quat[0] = 1;
  for (let b = 1; b < tree.length; b++) {
    const body = tree[b], p = body.parent, up = [pos[3 * p], pos[3 * p + 1], pos[3 * p + 2]], R = [quat[4 * p], quat[4 * p + 1], quat[4 * p + 2], quat[4 * p + 3]];
    let at, way;
    if (body.joints[0]?.type === FREE) {
      const i = body.joints[0].q, n = Math.hypot(q[i + 3], q[i + 4], q[i + 5], q[i + 6]);
      at = [q[i], q[i + 1], q[i + 2]];
      way = [q[i + 3] / n, q[i + 4] / n, q[i + 5] / n, q[i + 6] / n];
    } else {
      const step = turn(R, body.pos);
      at = [up[0] + step[0], up[1] + step[1], up[2] + step[2]];
      way = mul(R, body.quat);
      for (const j of body.joints) {
        if (j.type !== HINGE) throw new Error("only hinges and free bodies are expected");
        const half = q[j.q] / 2, s = Math.sin(half), pin = turn(way, j.at), hub = [at[0] + pin[0], at[1] + pin[1], at[2] + pin[2]];
        way = mul(way, [Math.cos(half), s * j.axis[0], s * j.axis[1], s * j.axis[2]]);
        const back = turn(way, j.at);
        at = [hub[0] - back[0], hub[1] - back[1], hub[2] - back[2]];
      }
    }
    pos.set(at, 3 * b);
    quat.set(way, 4 * b);
  }
  return { pos, quat };
}
