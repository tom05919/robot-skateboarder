// The film, shot by shot. Each one draws itself at `t` seconds after it starts, so any frame can be drawn on its own.
import { clip } from "./clips.js";
import { COLORS, Night, Sketch } from "./look.js";

const lerp = (a, b, u) => a + (b - a) * Math.min(1, Math.max(0, u)), ease = (u) => ((u = Math.min(1, Math.max(0, u))), u * u * (3 - 2 * u));
// Clip time at film time t: `keys` are [film seconds, clip seconds].
const warp = (t, keys) => {
  let i = 0;
  while (i < keys.length - 2 && t > keys[i + 1][0]) i++;
  const [[a, x], [b, y]] = [keys[i], keys[i + 1]];
  return x + ((t - a) / (b - a)) * (y - x);
};

// Seconds after takeoff that both feet are off the board, and that the front one is back, in the flat clip. Measured from its contacts.
const LEFT = .012, FOUND = .328;

export function build(canvas, paperCanvas, W, H, crowd) {
  const night = new Night(canvas, crowd.who.length), sketch = new Sketch(paperCanvas), wide = W / H;
  const root = 13;  // Where the rider starts in a pose. The board is at 0.

  // A camera that rolls along with the rider, like a filmer on another board.
  const follow = (c, t, stairs, { off, look = [0, 0, .55], fov = 105, fisheye = true, roll = 0, flash = 10 }) => {
    const q = c.pose(t), x = q[0];
    night.shoot({ poses: [q], stairs, camera: [x + off[0], off[1], off[2]], target: [x + look[0], look[1], look[2]], fov, fisheye, roll, flash });
  };
  const slam = (name, seconds, label, cam, stairs = 0, from = -.3) => ({
    name, seconds, caption: label, draw: (t) => follow(clip(name), clip(name).pop + from + t, stairs, cam),
    clip: name, time: (t) => clip(name).pop + from + t,
  });

  return [
    { name: "open", seconds: 3.2, clip: "ender", time: (t) => warp(t, [[0, 1.15], [.5, 1.62], [2.7, 1.98], [3.2, 2.02]]),
      draw(t) {  // Lying at the bottom of the stairs, as it comes at the lens.
        const c = clip("ender"), k = this.time(t), q = c.pose(k);
        night.shoot({ poses: [q], stairs: 3, camera: [.72, -.52, .3], target: [lerp(q[0], .42, .62), .04, .92], fov: 124, fisheye: true, flash: 7, roll: -.05 });
      } },
    { name: "title", seconds: 1.8, title: true, clip: "ender", time: () => 2.02,
      draw(t) { this.back.draw(3.2); }, },
    slam("slam1", 1.1, "6 hours in", { off: [.3, -.95, .24], fov: 112, look: [.02, 0, .62], roll: .06 }),
    slam("slam2", 1.05, "8 hours in", { off: [-.45, -2.5, .5], fov: 38, fisheye: false, look: [0, 0, .6], flash: 6 }),
    slam("slam3", 1.1, "14 hours in", { off: [.78, -.62, .2], fov: 116, look: [.05, 0, .6], roll: -.05 }),
    slam("slam4", 1.95, "1 day in", { off: [.05, -.98, .3], fov: 110, look: [0, 0, .6] }, 0, -.25),
    slam("first", 1.7, "2 days in", { off: [.42, -.9, .22], fov: 112, look: [.02, 0, .62], roll: .05 }),
    // What it feels instead of seeing: its joints, which way is down, and then nothing at all until a foot finds the board again.
    { name: "blind", seconds: 6.4, clip: "flat", say: [[.15, "It can't see its board"], [1.75, ["It feels its 29 joints", "and which way is down"]], [5.05, "Then its front foot finds it"]],
      time: (t) => warp(t, [[0, .5], [2.2, 1.6], [4.9, 1.6 + FOUND], [5.5, 2.1], [6.4, 2.75]]),
      draw(t) {
        const c = clip("flat"), k = this.time(t), q = c.pose(k);
        night.shoot({ poses: [q], camera: [q[0] + .25, -2.3, .5], target: [q[0] + .28, 0, .6], fov: 42, board: ease((t - 4.9) / .35), flash: 6 });
      },
      over(t, x, view) {
        const c = clip("flat"), k = this.time(t), q = c.pose(k), before = c.pose(k - .01), show = ease((t - 1.6) / .4) * (1 - ease((t - 5.6) / .4));
        view.joints(night, (j) => Math.abs(q[j.q] - before[j.q]) / .01, show);
        const off = Math.min(Math.max(k - (c.pop + LEFT), 0), FOUND - LEFT);
        if (off > 0) view.count(`${off.toFixed(2)} s`, "with nothing touching the board", ease((t - 2.25) / .2) * (1 - ease((t - 5.7) / .4)));
        if (k >= c.pop + FOUND) view.ring(night, "left_ankle_roll_link", (k - c.pop - FOUND) / .16);
      } },
    // A prediction made before the pop, and then what really happened on top of it.
    { name: "head", seconds: 7, paper: true, clip: "imagined", dark: true,
      say: [[.1, ["A second network learned", "to predict what happens next"]], [3, "And this is what the physics did"], [4.85, ["17 days of practice in the simulator,", "2.6 years in its predictions"]]],
      time: (t) => warp(t, [[0, 0], [2.5, .64], [7, .64]]),
      draw(t) {
        const g = clip("imagined"), c = clip("ender"), k = this.time(t), at = [0, .09, .17, .25, .34, .44, .54].filter((x) => x <= k + 1e-6);
        const real = t < 3 ? null : c.pose(g.start + Math.min(.64, ((t - 3) / 1.5) * .64));
        sketch.shoot({ ghosts: [...at.map((x) => g.pose(x)), g.pose(k)], real, camera: [.5, -6.4, 1.15], target: [.62, 0, .57], fov: 28 });
      },
      over(t, x, view) {
        if (t > 4.5) view.gap(sketch, clip("imagined").pose(.64), clip("ender").pose(clip("imagined").start + .64), ease((t - 4.5) / .3));
      } },
    slam("slam5", 1.35, "Then we gave it stairs", { off: [.75, -1.05, .3], fov: 122, look: [0, 0, .62] }, 3, -.25),
    slam("slam6", 1.7, ["It rolled in too slowly", "and came down on the last step"], { off: [-.3, -3, .8], fov: 40, fisheye: false, look: [.2, 0, .55], flash: 6 }, 3, .02),
    slam("slam8", 1.4, "", { off: [.5, -1, .24], fov: 116, look: [.1, 0, .45] }, 3, 0),
    { name: "one", seconds: 1.5, clip: "one", caption: "So we sent it in faster", time: (t) => clip("one").pop - .35 + t, draw(t) { follow(clip("one"), this.time(t), 1, { off: [.8, -.85, .24], fov: 118, look: [0, 0, .66] }); } },
    { name: "two", seconds: 1.5, clip: "two", caption: "", time: (t) => clip("two").pop - .35 + t,
      draw(t) { const q = clip("two").pose(this.time(t)); night.shoot({ poses: [q], stairs: 2, camera: [.5, -4.2, .7], target: [lerp(-.2, .9, t / 1.5), 0, .76], fov: 34, flash: 6 }); } },
    { name: "three", seconds: 1.6, clip: "three", caption: "", time: (t) => clip("three").pop - .35 + t, draw(t) { follow(clip("three"), this.time(t), 3, { off: [.95, -.85, .22], fov: 126, look: [0, 0, .82] }); } },
    { name: "crowd", seconds: crowd.seconds, caption: `${new Set(crowd.who).size} at once`,
      draw(t) {
        // Rows of riders, each a little behind the one in front. Every rider is a different attempt, falls included. record.py chose who goes where.
        const poses = crowd.who.map((who, i) => {
          const row = i % crowd.rows, column = Math.floor(i / crowd.rows), y = column * crowd.apart;
          const q = crowd.pose(who, crowd.begin + crowd.pace * t - row * crowd.gap + .04 * Math.sin(column * 9.1 + row * 4));
          q[1] += y, q[root + 1] += y;
          return q;
        });
        night.shoot({ poses, open: true, camera: [4.9 - .15 * t, -3.1, 1.35 + .12 * t], target: [-.9, 4.6, .62], fov: 46, flash: 1.6 });
      } },
    { name: "ender", seconds: 3.4, clip: "ender", caption: "", time: (t) => .55 + t,
      draw(t) {
        const q = clip("ender").pose(this.time(t));
        night.shoot({ poses: [q], stairs: 3, camera: [.42, -1.35, .42], target: [lerp(-.5, 1.9, ease((t - .6) / 1.6)), .2, .72], fov: 132, fisheye: true });
      } },
    { name: "replay", seconds: 5.6, clip: "ender", caption: ["In simulation, 94 of 100", "land down three stairs"], time: (t) => warp(t, [[0, 1.32], [3.9, 2.2], [4.7, 2.72], [5.6, 2.72]]),
      draw(t) {  // The cover: every so often it leaves a still behind.
        const c = clip("ender"), k = this.time(t), at = [.93, 1.45, 1.72, 2.02].filter((x) => x < k);
        night.shoot({ poses: [c.pose(k), ...at.map((x) => c.pose(x))], stairs: 3, camera: [.26 - .1, -.99, .435], target: [.26, 0, .7], fov: 2 * Math.max(.98, 1.5 / wide) * 57.3, fisheye: true, scale: 1 });
      } },
  ].map((s, i, all) => Object.assign(s, { back: all[0] }));
}
export { COLORS };
