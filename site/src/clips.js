// Recorded attempts: the pose of everything, 50 times a second.
let store;

export async function loadClips(base) {
  const [facts, bytes] = await Promise.all([fetch(`${base}attempts.json`).then((r) => r.json()), fetch(`${base}attempts.bin`).then((r) => r.arrayBuffer())]);
  store = Object.fromEntries(Object.entries(facts.clips).map(([name, c]) => [name, new Clip(c, new Int16Array(bytes, c.at, c.frames * c.width), facts.range)]));
}

export const clip = (name) => store[name];

class Clip {
  constructor(facts, numbers, range) {
    Object.assign(this, facts);
    this.numbers = numbers;
    this.unit = range / 32767;
    this.seconds = (facts.frames - 1) / 50;
    this.out = new Float64Array(facts.width);
  }

  // The pose at a time in seconds, blended between the two nearest recorded ones.
  pose(t) {
    const f = Math.min(Math.max(t, 0) * 50, this.frames - 1.001), i = Math.floor(f), u = f - i, n = this.width, a = i * n, q = this.out;
    for (let k = 0; k < n; k++) q[k] = ((1 - u) * this.numbers[a + k] + u * this.numbers[a + n + k]) * this.unit;
    for (const k of [3, 16]) {  // Quaternions may flip sign from one frame to the next.
      let same = 0;
      for (let j = 0; j < 4; j++) same += this.numbers[a + k + j] * this.numbers[a + n + k + j];
      if (same < 0) for (let j = 0; j < 4; j++) q[k + j] = ((1 - u) * this.numbers[a + k + j] - u * this.numbers[a + n + k + j]) * this.unit;
    }
    return q;
  }
}
