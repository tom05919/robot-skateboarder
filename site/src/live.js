// The playable part: real physics, the real policy and the real judge, stepped in the page.
import wasm from "@mujoco/mujoco/mujoco.wasm?url";
import { Judge } from "./judge.js";
import { unpack } from "./policy.js";
import { PERIOD } from "./spot.js";
import { Picture, Riders } from "./stage.js";
import { flight, LANE, RISE } from "./stairs.js";
import { World } from "./world.js";

const EDGE = -6.5;  // Rolling on the platform, the robot is moved back before the stairs come into view.
const $ = (id) => document.querySelector(id);

export function live(base) {
  const canvas = $("#live"), verdict = $("#verdict"), view = $(".skate-view"), arrow = $("#arrow"), buttons = { "tre flip": $("#do-tre"), ollie: $("#do-ollie") };
  const picture = new Picture(canvas, { shadow: 4 }), riders = new Riders(picture.scene, 1);
  let world, judge, before, now, owed = 0, last = 0, seen = false, tries = 0, landed = 0, cue = Infinity, busy = false, down = false, shown = 1, eye = null;
  let stairs = 0, steps = null, high = 0;  // How many stairs, their picture, and how high the robot is standing.

  const named = (trick) => (stairs ? `${trick} down ${stairs}` : trick), say = (text) => (verdict.textContent = text);

  async function load() {
    try {
      const [{ default: start }, facts, bytes, physics] = await Promise.all([import("@mujoco/mujoco"), fetch(`${base}policy.json`).then((r) => r.json()),
        fetch(`${base}policy.bin`).then((r) => r.arrayBuffer()), fetch(`${base}physics.mjb`).then((r) => r.arrayBuffer())]);
      world = new World(await start({ locateFile: () => wasm }), new Uint8Array(physics), unpack(facts, bytes));
      judge = new Judge(world);
      ride("ollie");
      for (const b of Object.values(buttons)) b.disabled = false;
      say("");
    } catch (error) {
      console.error(error);
      say("The physics didn't load. Refresh to try again");
    }
  }

  // Put the robot back on its board where it already was, set up for one trick.
  function ride(trick, wait) {
    const q = world.data.qpos, x = now && !stairs ? q[0] % PERIOD : 0;
    world.reset(named(trick), 1 + Math.floor(Math.random() * 24), wait);
    q[0] += x;
    q[world.root.q] += x;
    if (stairs) eye = null;
    before = now = Float64Array.from(q);
    down = false;
    cue = Infinity;
  }

  function go(trick) {
    if (!world) return;
    // An ollie starts from the riding stance, so it can follow straight on. A tre flip needs its own stance, so the robot sets up again.
    if (trick === "ollie" && !stairs && !busy && !down) world.policy.ready("ollie");
    else ride(trick);
    judge.start(trick, stairs);
    busy = true;
    cue = stairs ? "at the edge" : world.time + (trick === "ollie" ? 0.12 : 0.3);
    say("");
  }

  function finish(result) {
    busy = false;
    tries++;
    const won = result === judge.trick;
    landed += won;
    say(won ? "Landed" : result[0].toUpperCase() + result.slice(1));
    $("#tally").textContent = `${landed} of ${tries} landed`;
    if (won) world.policy.ready("ollie");
  }

  function step() {
    if (cue === "at the edge" ? world.due() : world.time >= cue - 1e-9) (world.policy.cued = true), (cue = Infinity);
    before = now;
    world.step(busy ? () => judge.watch() : null);
    const q = world.data.qpos, height = q[world.root.q + 2];
    const back = q[0] > 2 * PERIOD || (stairs && !busy && !down && q[0] < 0 && q[0] > EDGE);  // The yard repeats, so nobody sees this.
    if (back) q[0] -= PERIOD, (q[world.root.q] -= PERIOD), (before = null), eye && (eye[0] -= PERIOD);
    now = Float64Array.from(q);
    before ??= now;
    down ||= height < 0.42;
    if (busy && Math.round(world.time * 50) % 5 === 0) {
      const result = judge.judge();
      if (result) finish(result);
    } else if (down && !busy && verdict.textContent !== "It fell. Pick a trick to get back on") say("It fell. Pick a trick to get back on");
  }

  function draw(u) {
    const q = now.map((x, i) => before[i] + u * (x - before[i]));
    for (const k of [3, world.root.q + 3]) {
      let same = 0;
      for (let j = 0; j < 4; j++) same += before[k + j] * now[k + j];
      if (same < 0) for (let j = 0; j < 4; j++) q[k + j] = now[k + j];
    }
    const lane = stairs * LANE;
    riders.place(0, q, [0, -lane]);
    const at = [q[world.root.q] + (stairs && q[0] < 0.6 ? 1.3 : 0), q[world.root.q + 1] - lane];  // Look ahead on the platform, so the edge is seen coming.
    eye = eye ? [eye[0] + (at[0] - eye[0]) * 0.14, eye[1] + (at[1] - eye[1]) * 0.05] : at;
    picture.spot.follow(eye[0]);
    high += ((eye[0] < 0.4 ? 0.7 * stairs * RISE : 0) - high) * 0.06;
    picture.light(eye);
    const narrow = canvas.clientWidth < 620;
    picture.look(eye, { distance: stairs ? 9.4 : 8.2, height: 1.7, angle: -84, fov: narrow ? 34 : 27, aim: 1.22 + high });
    const want = $("#feel").checked ? 0 : 1;
    shown += Math.sign(want - shown) * Math.min(Math.abs(want - shown), 0.08);
    riders.boards(shown);
    picture.draw();
  }

  function frame(time) {
    if (!seen) return;
    requestAnimationFrame(frame);
    if (!world) return;
    const speed = Number(document.querySelector("input[name=speed]:checked").value);
    owed += Math.min((time - last) / 1000, 0.1) * speed;
    last = time;
    let steps = 0;
    while (owed >= 0.02 && steps++ < 4) step(), (owed -= 0.02);
    if (steps >= 4) owed = 0;
    draw(Math.min(owed / 0.02, 1));
  }

  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !seen) {
      seen = true;
      last = performance.now();
      if (!world && !load.started) (load.started = true), load();
      requestAnimationFrame(frame);
    } else if (!e.isIntersecting) seen = false;
  }, { rootMargin: "300px" }).observe(canvas);

  for (const input of document.querySelectorAll("input[name=stairs]")) input.addEventListener("change", () => {
    stairs = Number(input.value);
    if (steps) picture.scene.remove(steps);
    picture.scene.add((steps = flight(stairs, picture.spot.concrete)));
    high = 0.7 * stairs * RISE;
    busy = false;
    now = eye = null;
    if (world) ride("ollie", 6);
    say("");
  });
  for (const [trick, button] of Object.entries(buttons)) button.addEventListener("click", () => go(trick));
  addEventListener("keydown", (e) => {
    if (!seen || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "t" || e.key === "T") go("tre flip");
    if (e.key === "o" || e.key === "O") go("ollie");
  });

  // Drag to shove. Across the picture is along the board, and up the picture is away from the camera.
  let from = null;
  const point = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const aim = (to) => {
    const [line, dot] = arrow.children;
    arrow.classList.toggle("on", !!to);
    if (!to) return;
    for (const [k, v] of Object.entries({ x1: from[0], y1: from[1], x2: to[0], y2: to[1] })) line.setAttribute(k, v);
    dot.setAttribute("cx", to[0]), dot.setAttribute("cy", to[1]);
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!world) return;
    from = point(e);
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => from && aim(point(e)));
  canvas.addEventListener("pointerup", (e) => {
    if (!from) return;
    const to = point(e), dx = to[0] - from[0], dy = from[1] - to[1], long = Math.hypot(dx, dy);
    aim(null);
    from = null;
    if (long < 12) return;
    const newtons = Math.min(110, long * 0.4);
    world.shove([(dx / long) * newtons, (dy / long) * newtons, 0]);
    if (!busy && !down) say(`Shoved with ${Math.round(newtons)} newtons`);
  });
  canvas.addEventListener("pointercancel", () => (aim(null), (from = null)));
}
