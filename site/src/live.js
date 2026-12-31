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
  const canvas = $("#live"), verdict = $("#verdict"), reset = $("#reset-run"), pulse = $("#push"), buttons = { "tre flip": $("#do-tre"), ollie: $("#do-ollie") };
  const picture = new Picture(canvas, { shadow: 4 }), riders = new Riders(picture.scene, 1);
  let world, judge, before, now, owed = 0, last = 0, seen = false, tries = 0, landed = 0, cue = Infinity, busy = false, down = false, shown = 1, eye = null;
  let fisheye = true, watchUntil = 0;
  const lens = $("#live-lens");
  lens.onclick = () => {
    fisheye = !fisheye;
    lens.querySelector("span").textContent = fisheye ? "Fisheye" : "Classic";
    lens.title = fisheye ? "Switch to classic lens" : "Switch to fisheye lens";
    eye = null;
  };
  let stairs = 0, steps = null, high = 0;  // How many stairs, their picture, and how high the robot is standing.

  const named = (trick) => (stairs ? `${trick} down ${stairs}` : trick), say = (text, state = "ready") => {
    verdict.textContent = text;
    verdict.dataset.state = state;
  };

  async function load() {
    try {
      const [{ default: start }, facts, bytes, physics] = await Promise.all([import("@mujoco/mujoco"), fetch(`${base}policy.json`).then((r) => r.json()),
        fetch(`${base}policy.bin`).then((r) => r.arrayBuffer()), fetch(`${base}physics.mjb`).then((r) => r.arrayBuffer())]);
      world = new World(await start({ locateFile: () => wasm }), new Uint8Array(physics), unpack(facts, bytes));
      judge = new Judge(world);
      ride("ollie", stairs ? 6 : undefined);
      reset.disabled = false;
      for (const b of Object.values(buttons)) b.disabled = false;
      say("Ready");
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
    watchUntil = 0;
    cue = Infinity;
  }

  function go(trick) {
    if (!world || busy) return;
    // An ollie starts from the riding stance, so it can follow straight on. A tre flip needs its own stance, so the robot sets up again.
    if (trick === "ollie" && !stairs && !down) world.policy.ready("ollie");
    else ride(trick);
    watchUntil = 0;
    judge.start(trick, stairs);
    busy = true;
    cue = stairs ? "at the edge" : world.time + (trick === "ollie" ? 0.12 : 0.3);
    for (const b of Object.values(buttons)) b.disabled = true;
    say(trick === "ollie" ? "Ollie…" : "Tre flip…", "active");
  }

  function finish(result) {
    busy = false;
    for (const b of Object.values(buttons)) b.disabled = false;
    tries++;
    const won = result === judge.trick;
    landed += won;
    say(won ? "Landed" : result[0].toUpperCase() + result.slice(1), won ? "landed" : "miss");
    tally();
    if (won) {
      world.policy.ready("ollie");
      // Keep watching for a late fall until the original ride-away window ends.
      watchUntil = world.time + judge.remainingRide;
    }
  }

  function tally() {
    $("#tally").textContent = `${landed} of ${tries} landed`;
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
    if (busy && Math.round(world.time * 50) % 2 === 0) {
      const result = judge.judge({ playground: true });
      if (result) finish(result);
      else if (judge.landed && verdict.textContent !== "Rolling out…") say("Rolling out…", "active");
    } else if (down && !busy && verdict.dataset.state !== "miss") {
      if (world.time < watchUntil) {
        landed--;
        tally();
      }
      say("Fell off", "miss");
    }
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
    const at = [q[world.root.q] + (stairs && q[0] < 0.6 ? (fisheye ? .55 : 1.3) : 0), q[world.root.q + 1] - lane];  // Look ahead on the platform, so the edge is seen coming.
    const follow = fisheye ? .43 : .14;
    eye = eye ? [eye[0] + (at[0] - eye[0]) * follow, eye[1] + (at[1] - eye[1]) * .05] : at;
    picture.spot.follow(eye[0]);
    high += ((eye[0] < 0.4 ? 0.7 * stairs * RISE : 0) - high) * 0.06;
    picture.light(eye);
    const narrow = canvas.clientWidth < 620;
    const bend = fisheye ? .42 : 0;
    if (fisheye) {
      // Follow the board from just above the ground, ahead of the front truck.
      const distance = (stairs ? 1.58 : 1.14) + (narrow ? .24 : 0);
      picture.look(eye, { distance, height: .23 + high, angle: -66,
        fov: 2 * Math.atan(.87 / (1 - bend)) * 180 / Math.PI, aim: .69 + high });
    } else picture.look(eye, { distance: stairs ? 7.6 : 6.1, height: 1.24, angle: -82, fov: narrow && stairs ? 35 : 25, aim: .92 + high });
    const want = $("#feel").checked ? 0 : 1;
    shown += Math.sign(want - shown) * Math.min(Math.abs(want - shown), 0.08);
    riders.boards(shown);
    picture.draw(1, bend);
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

  new IntersectionObserver(entries => {
    const e = entries.at(-1);
    if (e.isIntersecting && !seen) {
      seen = true;
      last = performance.now();
      if (!world && !load.started) (load.started = true), load();
      requestAnimationFrame(frame);
    } else if (!e.isIntersecting) seen = false;
  }).observe(canvas);

  function restart() {
    if (!world) return;
    high = 0.7 * stairs * RISE;
    busy = false;
    now = eye = null;
    ride("ollie", 6);
    for (const b of Object.values(buttons)) b.disabled = false;
    say("Ready");
  }
  reset.onclick = restart;

  for (const input of document.querySelectorAll("input[name=stairs]")) input.addEventListener("change", () => {
    stairs = Number(input.value);
    if (steps) picture.scene.remove(steps);
    picture.scene.add((steps = flight(stairs, picture.spot.concrete)));
    restart();
  });
  for (const [trick, button] of Object.entries(buttons)) button.addEventListener("click", () => go(trick));
  addEventListener("keydown", (e) => {
    if (!seen || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "t" || e.key === "T") go("tre flip");
    if (e.key === "o" || e.key === "O") go("ollie");
  });

  // A tap pushes the torso across the board for 100 ms, even in slow motion.
  function push(event) {
    if (!world || down) return;
    watchUntil = 0; // A new push after a landing is a separate balance challenge.
    world.shove([0, 40, 0]);
    const rect = canvas.getBoundingClientRect();
    pulse.style.left = (event.detail ? event.clientX - rect.left : rect.width / 2) + "px";
    pulse.style.top = (event.detail ? event.clientY - rect.top : rect.height / 2) + "px";
    const motion = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    pulse.animate([{ opacity: 1, scale: motion ? .45 : 1 }, { opacity: 0, scale: 1 }], { duration: 380 });
  }
  canvas.addEventListener("click", push);
  canvas.addEventListener("keydown", (event) => {
    if (event.key === " " || event.key === "Enter") {
      event.preventDefault();
      if (!event.repeat) canvas.click();
    }
  });
}
