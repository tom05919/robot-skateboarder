// The trained policy, in plain JavaScript. It reads the robot's own sensors and nothing about the board.
// This mirrors src/skate.py, which runs the official tests.

// Half-precision numbers, which not every browser can read by itself.
function halves(buffer, at, size) {
  const bits = new Uint16Array(buffer, at, size), out = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const h = bits[i], e = (h >> 10) & 31, m = h & 1023;
    out[i] = (h & 32768 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : (2 ** -14 * m) / 1024);
  }
  return out;
}

export function unpack(facts, buffer) {
  const arrays = {};
  for (const [name, a] of Object.entries(facts.arrays)) {
    const size = a.shape.reduce((x, y) => x * y, 1);
    arrays[name] = Object.assign(a.type === "f2" ? halves(buffer, a.at, size) : new Float32Array(buffer, a.at, size), { shape: a.shape });
  }
  return { ...facts, arrays };
}

function layer(w, b, x) {
  const [rows, columns] = w.shape, y = new Float64Array(rows);
  for (let i = 0; i < rows; i++) {
    let sum = b[i];
    for (let j = 0, at = i * columns; j < columns; j++) sum += w[at + j] * x[j];
    y[i] = sum;
  }
  return y;
}

export class Policy {
  constructor(file) {
    this.file = file;
    const a = file.arrays;
    this.layers = {};
    for (const part of ["enc", "dec"]) {
      this.layers[part] = [];
      for (let i = 0; a[`w.${part}.${i}.weight`]; i += 2) this.layers[part].push([a[`w.${part}.${i}.weight`], a[`w.${part}.${i}.bias`]]);
    }
    this.sensors = 95;
    this.choose(Object.keys(file.tricks)[0]);
  }

  choose(trick) {
    this.trick = trick;
    this.facts = this.file.tricks[trick];
    this.reset();
  }

  reset() {
    this.frame = this.facts.wait;
    this.cued = false;
    this.history = null;
    this.before = Float64Array.from(this.row("act", 0));
  }

  // Go back to waiting without forgetting what the sensors have just said, so tricks can follow each other.
  ready(trick = this.trick) {
    this.trick = trick;
    this.facts = this.file.tricks[trick];
    this.frame = this.facts.wait;
    this.cued = false;
  }

  row(name, i) {
    const x = this.file.arrays[`${this.trick}.${name}`], n = x.shape[1];
    return x.subarray(i * n, (i + 1) * n);
  }

  run(part, x) {
    const layers = this.layers[part];
    layers.forEach(([w, b], i) => {
      x = layer(w, b, x);
      if (i < layers.length - 1) for (let k = 0; k < x.length; k++) if (x[k] < 0) x[k] = Math.expm1(x[k]);
    });
    return x;
  }

  norm(x, name, repeat = 1) {
    const mean = this.file.arrays[`w.${name}.mean`], spread = this.file.arrays[`w.${name}.var`], n = mean.length, y = new Float64Array(n * repeat);
    for (let i = 0; i < y.length; i++) y[i] = Math.min(20, Math.max(-20, (x[i] - mean[i % n]) / Math.sqrt(spread[i % n] + 1e-4)));
    return y;
  }

  // Joint angles and speeds, pelvis turn rate, which way is down, its own last command, and its heading.
  sense(robot) {
    const { q, qd, gyro, R } = robot, { q0 } = this.file.arrays, o = new Float64Array(this.sensors), n = q.length;
    for (let i = 0; i < n; i++) {
      o[i] = q[i] - q0[i];
      o[n + i] = qd[i];
      o[2 * n + 6 + i] = this.before[i];
    }
    const length = Math.hypot(R[0], R[3]);
    o.set(gyro, 2 * n);
    o.set([-R[6], -R[7], -R[8]], 2 * n + 3);
    o.set([R[0] / length, R[3] / length], 3 * n + 6);
    return o;
  }

  // Twenty milliseconds of control. Returns a target angle for each of the 29 motors.
  act(robot) {
    const o = this.sense(robot), { hist } = this.file, n = this.sensors, { q0, alpha, lo, hi } = this.file.arrays;
    if (!this.history) {
      this.history = new Float64Array(hist * n);
      for (let k = 0; k < hist; k++) this.history.set(o, k * n);
    } else {
      this.history.copyWithin(0, n);
      this.history.set(o, (hist - 1) * n);
    }
    if (this.cued && this.frame < this.facts.hold) this.frame = this.facts.hold;
    const code = this.run("enc", this.norm(this.row("goal", this.frame), "goal_norm")).map(Math.tanh);
    const x = new Float64Array(code.length + hist * n);
    x.set(code);
    x.set(this.norm(this.history, "obs_norm", hist), code.length);
    const change = this.run("dec", x), base = this.row("act", this.frame), target = new Float64Array(base.length);
    for (let i = 0; i < target.length; i++) {
      this.before[i] = Math.min(20, Math.max(-20, base[i] + change[i]));
      target[i] = Math.min(hi[i], Math.max(lo[i], q0[i] + alpha[i] * this.before[i]));
    }
    if (this.cued) this.frame = Math.min(this.frame + 1, this.file.arrays[`${this.trick}.act`].shape[0] - 1);
    return target;
  }

  // Seconds from the cue until the planned pop.
  get lead() {
    return (this.facts.pop - this.facts.hold) / 50;
  }
}
