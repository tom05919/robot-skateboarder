import * as THREE from "three";
import { clip } from "./clips.js";
import { Picture, Riders } from "./stage.js";
import { flight, RISE } from "./stairs.js";

// Times within the recorded attempts, with the cover frame near the pop.
const SHOTS = [
  { id: "tre", name: "Tre flip", cover: 1.81, angle: -118,
    description: document.querySelector("#description").textContent },
  { id: "ollie", name: "Ollie", cover: 2.91, angle: -74,
    description: "The back foot snaps the tail against the ground. The front foot guides the nose up, then levels the board in the air." },
  { id: "stairs", name: "3-stair tre flip", cover: 1.01, angle: -96,
    description: "The same tre flip, with a longer drop. The robot has to pop before the edge, clear all three steps and absorb the landing." },
];

export function replay() {
  const canvas = document.querySelector("#replay"), watch = document.querySelector("#watch");
  const scrub = document.querySelector("#seek"), rate = document.querySelector("#rate");
  const picture = new Picture(canvas, { plain: true, shadow: 1.8 }), rider = new Riders(picture.scene, 1);
  const steps = flight(3, new THREE.MeshStandardMaterial({ color: 0xbebfbd }), 8, .72);
  picture.scene.add(steps);
  picture.flash.intensity = 2.8;
  picture.fill.position.set(-5, -7, -3);
  picture.fill.intensity = 1.35;
  const rim = new THREE.DirectionalLight(0xcadfff, 2.35);
  rim.position.set(2, 3, 4);
  picture.scene.add(rim);
  rider.paints[7].roughness = .32;
  rider.boardPaints[9].color.set(0xffffff);

  let index, c, t, start, end, angle, playing, dragging, last, request, opening;
  let speed = .25;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function draw() {
    const q = c.pose(t);
    rider.place(0, q, [-q[13], -q[14]]);
    steps.visible = !!c.stairs;
    if (steps.visible) steps.position.set(c.edge - q[13], -q[14], 0);
    const drop = c.stairs ? c.stairs * RISE * THREE.MathUtils.smoothstep(t, c.pop, c.land) : 0;
    const elevation = (c.stairs || 0) * RISE - drop;
    const aspect = canvas.clientWidth / canvas.clientHeight;
    picture.look([.065, 0], { distance: 2.35, height: .54 + elevation, angle, aim: c.stairs ? .63 + elevation * .65 : .751,
      fov: 2 * Math.atan(Math.max(c.stairs ? 1.18 : .82, .85 / aspect) / 2.35) * 180 / Math.PI });
    picture.draw(playing ? 1 : 1.5);
    scrub.value = 1000 * (t - start) / (end - start);
    scrub.style.setProperty("--progress", scrub.value / 10 + "%");
  }

  function setPlaying(on) {
    cancelAnimationFrame(request);
    opening = false;
    playing = on;
    watch.querySelector("use").setAttribute("href", on ? "#pause" : "#play");
    watch.lastElementChild.textContent = on ? "Pause replay" : "Watch replay";
    if (on) {
      last = performance.now();
      request = requestAnimationFrame(frame);
    }
  }

  function frame(now) {
    t = Math.min(end, t + Math.max(0, Math.min(now - last, 100)) / 1000 * speed);
    last = now;
    draw();
    if (t === end) setPlaying(false);
    else request = requestAnimationFrame(frame);
  }

  function select(i) {
    setPlaying(false);
    index = (i + SHOTS.length) % SHOTS.length;
    const shot = SHOTS[index];
    c = clip(shot.id);
    start = c.pop - .53;
    end = c.land + .7;
    t = shot.cover;
    angle = shot.angle;
    document.querySelector("#description").textContent = shot.description;
    document.querySelector("#trick-title").textContent = shot.id === "stairs" ? "3 stairs" : shot.name;
    document.querySelector("#clip-name").textContent = shot.name;
    canvas.setAttribute("aria-label", "G1 " + shot.name + " replay. Drag horizontally to rotate the view.");
    draw();
    if (!reduced.matches) {
      opening = true;
      const begin = performance.now();
      const reveal = (time) => {
        const u = (1 - Math.min(1, (time - begin) / 1100)) ** 3;
        t = shot.cover - .05 * u;
        angle = shot.angle + 34 * u;
        draw();
        opening = u > 0;
        if (opening) request = requestAnimationFrame(reveal);
      };
      request = requestAnimationFrame(reveal);
    }
  }

  document.querySelector("#prev").onclick = () => select(index - 1);
  document.querySelector("#next").onclick = () => select(index + 1);
  watch.onclick = () => {
    if (!playing && (opening || t === SHOTS[index].cover || t === end)) t = start;
    setPlaying(!playing);
  };
  scrub.oninput = () => {
    setPlaying(false);
    t = start + scrub.value / 1000 * (end - start);
    draw();
  };
  rate.onclick = () => {
    speed = speed === 1 ? .25 : speed * 2;
    rate.textContent = speed + "×";
  };
  canvas.onpointerdown = (e) => {
    if (opening) setPlaying(false);
    dragging = e.clientX;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (dragging == null) return;
    angle -= (e.clientX - dragging) / canvas.clientWidth * 300;
    dragging = e.clientX;
    draw();
  };
  canvas.onlostpointercapture = () => dragging = null;
  new ResizeObserver(() => c && draw()).observe(canvas);
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !c) {
      document.querySelector("#tricks").classList.add("visible");
      select(0);
      for (const el of document.querySelectorAll(".tricks :disabled")) el.disabled = false;
    }
    if (!e.isIntersecting && playing) setPlaying(false);
  }).observe(canvas);
}
