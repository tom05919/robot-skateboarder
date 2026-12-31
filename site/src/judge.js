// The project's own scorer, src/events.py, for one attempt at a time. It reads every physics step, 1600 a second.
import { RISE } from "./stairs.js";

const HZ = 1600, TURN = Math.PI / 4, AIR_S = 0.1, GAP_M = 0.05, CATCH_S = 0.1, RIDE_S = 2.5, ROLL = 0.05, LAPSE_S = 0.05, SETUP_S = 0.3, FREE_S = 0.05, REAR_AXLE = 0.199;
const TURNS = { ollie: [0, 0], "tre flip": [-2 * Math.PI, -2 * Math.PI] };
// The playground calls the landing promptly. The full test keeps its original ride-away window.
const PLAY_RIDE_S = .3, PLAY_LAPSE_S = .1;
const FLAGS = ["front", "rear", "footDown", "bodyDown", "tail", "wheels", "deck", "held", "stairs"];

const runs = (flag, value) => {
  const out = [];
  for (let i = 0, start = -1; i <= flag.length; i++) {
    const on = i < flag.length && !!flag[i] === value;
    if (on && start < 0) start = i;
    if (!on && start >= 0) out.push([start, i]), (start = -1);
  }
  return out;
};

// Join contacts that are apart for less than `gap` seconds.
const join = (flag, gap = 0.005) => {
  const out = flag.slice();
  for (const [a, b] of runs(flag, false)) if (b - a < gap * HZ && a > 0 && b < flag.length) out.fill(1, a, b);
  return out;
};

export class Judge {
  constructor(world) {
    this.world = world;
    const m = world.model, board = m.body("board").id, wheels = new Set();
    for (const name of ["rear_left", "rear_right", "front_left", "front_right"]) wheels.add(m.geom_bodyid[m.geom(name).id]);
    // Which flag each pair of shapes raises.
    this.kind = Array.from({ length: m.ngeom }, (_, g) => {
      const name = m.geom(g).name, body = m.geom_bodyid[g];
      return name === "ground" ? "ground" : name.startsWith("stair") ? "stair" : wheels.has(body) ? "wheel" : m.body_rootid[body] === board ? (name === "tail" ? "tail" : "deck")
        : name.startsWith("g1_left_foot") ? "front" : name.startsWith("g1_right_foot") ? "rear" : "body";
    });
    this.pelvis = m.body("g1_pelvis").id;
    this.board = board;
    this.start("ollie");
  }

  start(trick, stairs = 0) {
    this.trick = trick;
    this.stairs = stairs;
    this.log = Object.fromEntries([...FLAGS, "yaw", "spin", "flip", "vx", "up", "gap", "x"].map((k) => [k, []]));
    this.turned = [0, 0];
    this.verdict = null;
    this.landed = null;
  }

  // Call after every physics step.
  watch() {
    const { data, model } = this.world, { log, kind } = this, now = {};
    const list = data.contact;
    for (let i = 0, n = data.ncon; i < n; i++) {
      const c = list.get(i), a = kind[c.geom1], b = kind[c.geom2];
      c.delete();
      for (const [x, y] of [[a, b], [b, a]]) {
        if (y === "ground" || y === "stair") {
          if (y === "stair") now.stairs = 1;
          if (x === "front" || x === "rear") now.footDown = 1;
          if (x === "body") now.bodyDown = 1;
          if (x === "tail") now.tail = 1;
          if (x === "wheel") now.wheels = 1;
          if (x === "deck") now.deck = 1;
        } else if (y === "deck" || y === "tail" || y === "wheel") {
          if ((x === "front" || x === "rear") && y !== "wheel") now[x] = 1;
          if (x === "body") now.held = 1;
        }
      }
    }
    list.delete();  // MuJoCo hands out a copy each time, and the browser never frees it by itself.
    for (const k of FLAGS) log[k].push(now[k] || 0);
    const R = data.xmat, b = 9 * this.board, v = data.qvel;
    this.turned[0] += v[5] / HZ;
    this.turned[1] += v[3] / HZ;
    log.spin.push(this.turned[0]);
    log.flip.push(this.turned[1]);
    let yaw = Math.atan2(R[b + 3], R[b]);
    const last = log.yaw.at(-1);
    if (last !== undefined) yaw += 2 * Math.PI * Math.round((last - yaw) / (2 * Math.PI));
    log.yaw.push(yaw);
    log.vx.push(v[0]);
    log.x.push(data.xpos[3 * this.board]);
    log.up.push(R[9 * this.pelvis + 8]);
    log.gap.push(now.wheels || now.tail || now.deck ? 0 : this.clearance());
  }

  // Lowest point of the board above the ground. Every shape of the board is a few centimetres across, so its wheels, nose and tail decide.
  clearance() {
    const { data, model } = this.world, p = data.xpos, R = data.xmat, b = this.board, z = p[3 * b + 2], up = [R[9 * b + 6], R[9 * b + 7], R[9 * b + 8]];
    let low = Infinity;
    for (const x of [-0.365, 0.365]) low = Math.min(low, z + x * up[0] - 0.09 * Math.abs(up[1]) + 0.03 * up[2] - 0.008);
    for (const x of [-0.18, 0.18]) for (const y of [-0.0875, 0.0875]) low = Math.min(low, z + x * up[0] + y * up[1] - 0.058 * up[2] - 0.025);
    return Math.max(0, low);
  }

  // The trick's name if it was landed, or what went wrong first. Null while it is too early to say.
  judge({ playground = false } = {}) {
    const { log, trick } = this, n = log.vx.length, touching = join(log.wheels.map((w, i) => w || log.tail[i] || log.deck[i]));
    const down = log.footDown.findIndex((f, i) => f || log.bodyDown[i]), first = down < 0 ? Infinity : down;
    const air = runs(touching, false).sort((p, q) => q[1] - q[0] - (p[1] - p[0]))[0];
    // A bump during the approach isn't the jump. Bound the wait if a push prevents takeoff.
    if (playground && first === Infinity && (!air || air[1] - air[0] < AIR_S * HZ)) {
      return n < 4 * HZ ? null : "board never took off";
    }
    const wait = first === Infinity ? null : "fell";
    if (!air || air[1] - air[0] < 0.02 * HZ) return wait && "fell before the pop";
    const [a, b] = air;
    if (b >= n) return first < n && first <= b ? "came off the board" : null;
    this.landed = b;
    if (!log.tail.slice(Math.max(0, a - 0.1 * HZ), a + 1).some(Boolean)) return "no pop off the tail";
    if (b - a < AIR_S * HZ || Math.max(...log.gap.slice(a, b)) - this.stairs * RISE < GAP_M) return first < n || n - b > CATCH_S * HZ ? "barely left the ground" : null;
    if (first < b) return "came off the board";
    if (this.stairs && log.stairs.slice(a).some(Boolean)) return "hit the stairs";
    if (this.stairs && log.x[a] > REAR_AXLE) return "popped after the edge";
    const lapse = playground ? PLAY_LAPSE_S : LAPSE_S;
    const end = b + CATCH_S * HZ + (playground ? PLAY_RIDE_S : RIDE_S) * HZ;
    const at = Math.min(b + CATCH_S * HZ, n - 1);
    if (n <= b + CATCH_S * HZ) return null;
    if (trick === "ollie") {
      if (Math.abs(log.spin[b] - log.spin[a]) > TURN || Math.abs(log.flip[b] - log.flip[a]) > TURN) return "the board turned";
    } else {
      const feet = join(log.front).map((f, i, all) => f || this.rearJoined(i));
      this.joined = null;
      const free = Math.max(0, ...runs(feet.slice(a, b), false).map(([x, y]) => y - x));
      if (free < FREE_S * HZ) return "the board never left the feet";
      const from = Math.max(0, a - SETUP_S * HZ), got = [log.yaw[at] - log.yaw[from], log.flip[at] - log.flip[from]];
      if (got.some((x, i) => Math.abs(x - TURNS[trick][i]) > TURN)) return "the board did not turn all the way";
    }
    const steady = (flag) => join(flag, lapse), front = steady(log.front), rear = steady(log.rear);
    const both = steady(log.front.map((f, i) => f && log.rear[i])), wheels = steady(log.wheels), roll = steady(log.vx.map((v) => (v >= ROLL ? 1 : 0)));
    if (n > at + lapse * HZ && !(front[at] && rear[at])) return "missed the catch";
    const stop = Math.min(n - Math.ceil(lapse * HZ), end);
    if (first <= (playground ? n : Math.min(n, end))) return "landed, then fell";
    for (let i = at; i < stop; i++) {
      if (!both[i] || !wheels[i] || log.up[i] < 0.7) return "landed, then lost it";
      if (log.held[i]) return "held on to the board";
      if (!roll[i]) return "stopped rolling";
    }
    return n > end + lapse * HZ ? trick : null;
  }

  get remainingRide() {
    return CATCH_S + RIDE_S - (this.log.vx.length - this.landed) / HZ;
  }

  rearJoined(i) {
    this.joined ||= join(this.log.rear);
    return this.joined[i];
  }
}
