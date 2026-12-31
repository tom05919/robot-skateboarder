// Both sequences use recorded tre flips. Match their pop and landing when
// switching lenses, and slow down only the flight.
import * as THREE from "three";
import { clip } from "./clips.js";
import { EquidistantLens } from "./fisheye.js";
import { sky } from "./spot.js";
import { Picture, Riders } from "./stage.js";
import { flight } from "./stairs.js";

const CLASSIC = [1.38, 1.69, 1.758, 1.795, 1.86, 1.93, 2.0, 2.09, 2.28, 3.2];
const WIDE = [.08, .70, .967, 1.27];
const PLAYBACK = [0, .6, 2.5, 3.68];
const FLAT_TIME = [.75, 1.68, 2.136, CLASSIC.at(-1)];
const STAIR_TIME = [WIDE[0], .84, 1.46, 2];
const LAST = PLAYBACK.at(-1);

function remap(t, from, to) {
  const i = t < from[1] ? 0 : t < from[2] ? 1 : 2;
  return THREE.MathUtils.mapLinear(t, from[i], from[i + 1], to[i], to[i + 1]);
}

export function hero() {
  const flat = clip("tre"), stairs = clip("stairs");
  const flash = new THREE.SpotLight(0xfffaf1, 1, 0, 1.4, .42, 1.7);
  const picture = new Picture(document.querySelector("#hero"), { flash });
  const riders = new Riders(picture.scene, CLASSIC.length + 1), scrub = document.querySelector("#scrub");
  const play = document.querySelector("#play-cover"), lens = document.querySelector("#lens");
  for (const lines of picture.spot.marks) lines.visible = false;
  picture.scene.background = sky("#091c46", "#b6c5e6", "#3366b2");
  picture.scene.fog.color.set(0x758cbb);
  picture.fill.position.set(4, 5, 3);
  picture.fill.color.set(0x8cbaff);
  picture.fill.intensity = 1.8;
  picture.ambient.color.set(0x82aaff);
  picture.ambient.groundColor.set(0x4a5571);
  picture.ambient.intensity = .85;
  flash.shadow.camera.near = .08;
  flash.shadow.camera.far = 30;
  const fisheye = new EquidistantLens();
  const concrete = picture.spot.concrete;
  concrete.map = concrete.map.clone();
  concrete.map.wrapS = THREE.RepeatWrapping;
  concrete.map.repeat.x = 18;
  const steps = flight(stairs.stairs, concrete, 16, 1.6);
  steps.position.y = 1.12;
  picture.scene.add(steps);

  const word = document.querySelector("#spin");
  const letters = [...word.textContent].map(x => Object.assign(document.createElement("span"), { textContent: x === " " ? "\u00a0" : x }));
  word.replaceChildren(...letters);

  let times = STAIR_TIME, elapsed = LAST, playing = false, request;

  function selectLens() {
    const wide = times === STAIR_TIME;
    steps.visible = wide;
    picture.lens = wide ? fisheye : null;
    riders.boardPaints[9].color.set(wide ? 0xffffff : 0xc4c8cc);
    lens.querySelector("span").textContent = wide ? "Fisheye" : "Classic";
    lens.title = wide ? "Switch to classic lens" : "Switch to fisheye lens";
    picture.canvas.setAttribute("aria-label", wide ? "A G1 lands a tre flip down three stairs, seen from the bottom step" :
      "A flatground tre flip in a schoolyard, captured in a photo sequence from crouch to ride away");
  }

  function drawStairs(t, aspect) {
    // Leave a still as the rider passes each exposure. Waiting for the
    // silhouettes to separate makes the board pop back into view in slow motion.
    const narrow = aspect < 1;
    const settle = THREE.MathUtils.smoothstep(t, 1.54, STAIR_TIME.at(-1));
    const shift = [-stairs.edge, 0];
    const current = stairs.pose(t);
    // pose() reuses its buffer, so save the board position before reading the stills.
    const board = current[0];
    let count = 0;
    if (!narrow || settle < 1) riders.place(count++, current, shift);
    for (const at of WIDE) {
      if (at >= t || (narrow && at !== WIDE[2])) continue;
      riders.place(count++, stairs.pose(at), shift);
    }
    for (const mesh of riders.meshes) mesh.count = count;

    if (narrow) {
      // Follow the drop from just above the platform. Pull back as the
      // camera swings from the rolling rider to the frozen midair frame.
      const approach = 1 - THREE.MathUtils.smoothstep(t, .82, 1.02);
      const landing = THREE.MathUtils.smoothstep(t, 1.22, stairs.land) * (1 - settle);
      const height = .39 + .28 * approach - .21 * landing;
      const center = THREE.MathUtils.lerp(board - stairs.edge, -.03, settle);
      const pullback = 4 * settle * (1 - settle);
      picture.look([center, 0], {
        distance: Math.max(.93, .44 / aspect) + pullback * 1.25,
        height, aim: height + .18 - .10 * approach - .13 * landing, angle: -63, fov: 156,
      });
    } else {
      const short = 1 - THREE.MathUtils.smoothstep(picture.canvas.clientHeight, 700, 1000);
      // Keep every exposure pinned to its original spot through touchdown.
      const half = Math.max(.98 + .05 * short, 1.5 / aspect);
      picture.look([.26, 0], {
        distance: .98 + .14 * short, height: .435, angle: -84,
        aim: .7 - .038 * short, fov: THREE.MathUtils.radToDeg(2 * half),
      });
    }
  }

  function drawClassic(t, aspect) {
    // Stretch the flatground sequence horizontally like a magazine spread.
    const place = time => {
      let i = 0;
      while (i < CLASSIC.length - 2 && time > CLASSIC[i + 1]) i++;
      return (i + (time - CLASSIC[i]) / (CLASSIC[i + 1] - CLASSIC[i]) - (CLASSIC.length - 1) / 2) * .8;
    };
    let count = 0;
    const expose = at => {
      const q = flat.pose(at);
      riders.place(count++, q, [place(at) - q[0], -q[1]]);
    };
    for (const at of CLASSIC) if (at <= t) expose(at);
    if (t < CLASSIC.at(-1) - .01) expose(t);
    for (const mesh of riders.meshes) mesh.count = count;
    const narrow = aspect < 1.04;
    const across = aspect > 1.2 ? 13.2 : 10.2;
    picture.look([narrow ? place(Math.max(t, CLASSIC[0])) * .94 : .1, 0], narrow ?
      { distance: 9.5, height: 1.8, angle: -92, fov: 33, aim: -.55 } :
      { distance: 11.4, height: 2.05, angle: -93, fov: 2 * Math.atan(across / aspect / 22.8) * 180 / Math.PI, aim: .5 + across / aspect * .03 });
  }

  function draw() {
    const aspect = picture.canvas.clientWidth / picture.canvas.clientHeight;
    const t = remap(elapsed, PLAYBACK, times);
    const flatTime = remap(elapsed, PLAYBACK, FLAT_TIME);
    letters.forEach((s, i) => {
      const p = THREE.MathUtils.smoothstep(flatTime, 1.74 + i * .022, 2.04 + i * .022);
      s.style.fontStretch = (50 + 60 * Math.abs(Math.cos(2 * Math.PI * p))).toFixed(0) + "%";
    });
    if (times === STAIR_TIME) drawStairs(t, aspect);
    else drawClassic(t, aspect);
    // A flash just above the lens follows the camera. Compensate for the
    // longer shooting distance in Classic while keeping the falloff in depth.
    const { camera } = picture;
    flash.position.copy(camera.position);
    flash.position.x -= .18;
    flash.position.z += .32;
    camera.getWorldDirection(flash.target.position).add(camera.position);
    flash.intensity = times === STAIR_TIME ? 10 : 5 * Math.pow(-camera.position.y, flash.decay);
    picture.draw(times === STAIR_TIME && elapsed === LAST ? 1.5 : 1);
    scrub.value = THREE.MathUtils.mapLinear(t, times[0], times.at(-1), 0, 1000);
    scrub.style.setProperty("--progress", scrub.value / 10 + "%");
  }

  function setPlaying(on) {
    cancelAnimationFrame(request);
    playing = on;
    play.querySelector("use").setAttribute("href", on ? "#pause" : elapsed === LAST ? "#reset" : "#play");
    play.setAttribute("aria-label", on ? "Pause sequence" : elapsed === LAST ? "Replay sequence" : "Play sequence");
    if (!on) return;
    if (elapsed === LAST) elapsed = 0;
    const begin = performance.now() - elapsed * 1000;
    const frame = now => {
      elapsed = THREE.MathUtils.clamp((now - begin) / 1000, 0, LAST);
      draw();
      if (elapsed === LAST) setPlaying(false);
      else request = requestAnimationFrame(frame);
    };
    request = requestAnimationFrame(frame);
  }

  play.onclick = () => setPlaying(!playing);
  lens.onclick = () => {
    times = times === STAIR_TIME ? FLAT_TIME : STAIR_TIME;
    selectLens();
    draw();
  };
  scrub.oninput = () => {
    const t = THREE.MathUtils.lerp(times[0], times.at(-1), scrub.value / 1000);
    elapsed = remap(t, times, PLAYBACK);
    setPlaying(false);
    draw();
  };
  // Draw once during setup so an unavailable WebGL context falls back to the cover still.
  selectLens();
  elapsed = matchMedia("(prefers-reduced-motion: reduce)").matches || scrollY >= innerHeight ? LAST : 0;
  draw();
  setPlaying(elapsed === 0);
  new ResizeObserver(draw).observe(picture.canvas);
  new IntersectionObserver(([e]) => {
    if (!e.isIntersecting && playing) {
      elapsed = LAST;
      setPlaying(false);
      draw();
    }
  }).observe(picture.canvas);
}
