// Attempts from record.py, with every pose at 400 Hz.
let store;

export async function loadClips() {
  const facts = await fetch("/data/clips.json").then((r) => r.json());
  store = Object.fromEntries(await Promise.all(Object.entries(facts).map(async ([name, f]) =>
    [name, new Clip(f, new Float32Array(await fetch(`/data/${name}.bin`).then((r) => r.arrayBuffer())))])));
}

export const clip = (name) => store[name];

// Every rider of the crowd, each its own attempt.
export async function loadCrowd() {
  const f = await fetch("/data/crowd.json").then((r) => r.json()), x = new Int16Array(await fetch("/data/crowd.bin").then((r) => r.arrayBuffer())), unit = f.range / 32767, size = f.frames * f.width;
  return { ...f, pose(who, t) {
    const at = Math.min(Math.max(t, 0) * f.rate, f.frames - 1.001), i = Math.floor(at), u = at - i, a = who * size + i * f.width, q = new Float64Array(f.width);
    for (let k = 0; k < f.width; k++) q[k] = ((1 - u) * x[a + k] + u * x[a + f.width + k]) * unit;
    for (const k of [3, 16]) {
      let same = 0;
      for (let j = 0; j < 4; j++) same += x[a + k + j] * x[a + f.width + k + j];
      if (same < 0) for (let j = 0; j < 4; j++) q[k + j] = ((1 - u) * x[a + k + j] - u * x[a + f.width + k + j]) * unit;
    }
    return q;
  } };
}

class Clip {
  constructor(facts, numbers) {
    Object.assign(this, facts, { numbers, seconds: (facts.frames - 1) / facts.rate });
  }

  // A new array each time, blended between the two nearest poses.
  pose(t) {
    const f = Math.min(Math.max(t, 0) * this.rate, this.frames - 1.001), i = Math.floor(f), u = f - i, n = this.width, a = i * n, x = this.numbers, q = new Float64Array(n);
    for (let k = 0; k < n; k++) q[k] = (1 - u) * x[a + k] + u * x[a + n + k];
    for (const k of [3, 16]) {  // Quaternions may flip sign from one frame to the next.
      let same = 0;
      for (let j = 0; j < 4; j++) same += x[a + k + j] * x[a + n + k + j];
      if (same < 0) for (let j = 0; j < 4; j++) q[k + j] = (1 - u) * x[a + k + j] - u * x[a + n + k + j];
    }
    return q;
  }
}
