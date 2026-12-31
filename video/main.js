import "@fontsource-variable/anybody/standard.css";
import * as THREE from "three";
import { loadShapes } from "@site/stage.js";
import { loadClips } from "./clips.js";
import { build, COLORS } from "./shots.js";

const ask = new URLSearchParams(location.search), W = +(ask.get("w") ?? 1920), H = +(ask.get("h") ?? 1080), FPS = +(ask.get("fps") ?? 60);
const [scene, paper, film] = ["scene", "paper", "film"].map((id) => document.getElementById(id));
for (const c of [scene, paper, film]) Object.assign(c.style, { width: `${W}px`, height: `${H}px` });
Object.assign(film, { width: W, height: H });
const x = film.getContext("2d"), unit = H / 1080;

const font = (size, weight = 700, stretch = 100) => ((x.font = `${weight} ${size * unit}px "Anybody Variable"`), (x.fontStretch = "normal"), (x.fontVariationSettings = `"wdth" ${stretch}`), (x.letterSpacing = `${-.02 * size * unit}px`));

function caption(lines, dark, t, seconds) {
  if (!lines?.length) return;
  lines = [lines].flat();
  x.save();
  if (!dark) {  // A little shade, so words never sit on something white.
    const shade = x.createLinearGradient(0, H * .66, 0, H);
    shade.addColorStop(0, "rgba(6, 12, 34, 0)"), shade.addColorStop(1, "rgba(6, 12, 34, .62)");
    x.fillStyle = shade, x.fillRect(0, H * .66, W, H * .34);
  }
  x.globalAlpha = Math.min(1, t / .12);
  x.fillStyle = dark ? COLORS.ink : COLORS.paper;
  x.textBaseline = "alphabetic";
  font(66);
  lines.forEach((s, i) => x.fillText(s, 96 * unit, H - (92 + (lines.length - 1 - i) * 74) * unit));
  x.restore();
}

let tree;
const at3 = (picture, p) => {  // Where a point in the yard lands on the film.
  const v = new THREE.Vector3(...p).project(picture.camera);
  return [((v.x + 1) / 2) * W, ((1 - v.y) / 2) * H];
};

// What gets drawn on top of a shot to explain it.
const view = {
  joints(night, speed, show) {
    if (show <= 0) return;
    const { pos } = night.riders, place = (b) => at3(night.picture, [pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]]);
    x.save();
    x.globalAlpha = show;
    tree.forEach((body, b) => {
      for (const j of body.joints) if (j.type === 3 && !body.board) {
        const [u, v] = place(b), r = (5 + 1.5 * Math.min(12, speed(j))) * unit;
        x.beginPath(), x.arc(u, v, r, 0, 7);
        x.fillStyle = "rgba(32, 78, 250, .9)", x.fill();
        x.lineWidth = 2.2 * unit, x.strokeStyle = COLORS.paper, x.stroke();
      }
    });
    const b = tree.findIndex((t) => t.name === "g1_pelvis" || t.name === "pelvis"), p = [pos[3 * b], pos[3 * b + 1] - .12, pos[3 * b + 2]], [u, v] = at3(night.picture, p), [, w] = at3(night.picture, [p[0], p[1], p[2] - .3]);
    x.lineWidth = 7 * unit, x.lineCap = "round", x.strokeStyle = x.fillStyle = "#ffe665";
    x.beginPath(), x.moveTo(u, v), x.lineTo(u, w - 12 * unit), x.stroke();
    x.beginPath(), x.moveTo(u, w + 8 * unit), x.lineTo(u - 15 * unit, w - 18 * unit), x.lineTo(u + 15 * unit, w - 18 * unit), x.fill();
    x.restore();
  },
  count(number, label, show) {
    x.save();
    x.globalAlpha = show;
    x.fillStyle = COLORS.paper;
    font(150);
    x.fillText(number, 1240 * unit, H - 160 * unit);
    font(40, 500);
    x.fillText(label, 1246 * unit, H - 96 * unit);
    x.restore();
  },
  ring(night, name, u) {
    if (u > 1) return;
    const b = tree.findIndex((t) => t.name.endsWith(name)), { pos } = night.riders, [a, c] = at3(night.picture, [pos[3 * b], pos[3 * b + 1], pos[3 * b + 2] - .03]);
    x.save();
    x.globalAlpha = 1 - u;
    x.lineWidth = 8 * unit, x.strokeStyle = "#ffe665";
    x.beginPath(), x.arc(a, c, (26 + 90 * u) * unit, 0, 7), x.stroke();
    x.restore();
  },
  gap(sketch, guess, real, show) {
    const [a, b] = [guess, real].map((q) => at3(sketch.picture, q)), cm = Math.round(100 * Math.hypot(...[0, 1, 2].map((i) => guess[i] - real[i])));
    x.save();
    x.globalAlpha = show;
    x.strokeStyle = x.fillStyle = COLORS.ink;
    x.lineWidth = 3 * unit;
    const u = Math.max(a[0], b[0]) + 120 * unit, v = (a[1] + b[1]) / 2;
    x.beginPath(), x.moveTo(Math.max(a[0], b[0]) + 70 * unit, v), x.lineTo(u, v), x.stroke();
    font(64);
    x.fillText(`${cm} cm off`, u + 18 * unit, v + 8 * unit);
    font(34, 500);
    x.fillText("after 0.64 seconds", u + 20 * unit, v + 54 * unit);
    x.restore();
  },
};

function draw(shot, t) {
  shot.draw(t);
  x.fillStyle = COLORS.paper;
  x.fillRect(0, 0, W, H);
  if (!shot.card) x.drawImage(shot.paper ? paper : scene, 0, 0, W, H);
  if (shot.title) {
    x.fillStyle = `rgba(6, 12, 34, ${.42 * Math.min(1, t / .15)})`;
    x.fillRect(0, 0, W, H);
    x.fillStyle = COLORS.paper;
    font(122);
    // Each letter of the trick turns over once, as wide as a board would look.
    const words = "A robot learned to ", trick = "tre flip", y = H * .9;
    let at = (W - x.measureText(words + trick).width) / 2;
    x.textAlign = "left";
    x.fillText(words, at, y);
    at += x.measureText(words).width;
    [...trick].forEach((c, i) => {
      const w = x.measureText(c).width, u = Math.min(1, Math.max(0, (t - .15 - i * .045) / .55)), turn = Math.cos(2 * Math.PI * u * u * (3 - 2 * u));
      x.save();
      x.translate(at + w / 2, 0);
      x.scale(Math.max(.03, Math.abs(turn)), 1);
      x.fillText(c, -w / 2, y);
      x.restore();
      at += w;
    });
    x.textAlign = "left";
  }
  if (shot.card) {
    x.fillStyle = COLORS.blue;
    x.save();
    x.translate(W / 2 - 32 * 3.4 * unit, H * .3);
    x.scale(3.4 * unit, 3.4 * unit);
    x.fill(new Path2D("M2 31l17 1L52 7l11-1-3 9-36 26H10zM3 24l23-9-11 9zm17-11L43 2l-9 9z"));
    for (const [a, b] of [[28, 45], [54, 26]]) x.beginPath(), x.arc(a, b, 5.5, 0, 7), x.fill();
    x.restore();
    x.fillStyle = COLORS.ink;
    x.textAlign = "center";
    font(112);
    x.fillText("Project Tre Flip", W / 2, H * .62);
    font(40, 500);
    x.fillText("Everything here is a simulation. Skate it in your browser.", W / 2, H * .71);
    x.textAlign = "left";
  }
  const said = shot.say?.findLast(([from]) => t >= from);
  if (shot.say ? said : shot.caption) caption(said ? said[1] : shot.caption, shot.dark, said ? t - said[0] : t, shot.seconds);
  shot.over?.(t, x, view);
}

const send = async (name, extra = "") => {
  const blob = await new Promise((r) => film.toBlob(r, "image/png"));
  await fetch(`/${name}?${extra}`, { method: "POST", body: blob });
};

try {
  await Promise.all([loadShapes("/site/"), loadClips(), document.fonts.load('700 60px "Anybody Variable"')]);
  tree = (await fetch("/site/shapes.json").then((r) => r.json())).tree;
  const shots = build(scene, paper, W, H);
  if (ask.get("still")) {
    for (const item of ask.get("still").split(",")) {
      const [name, at] = item.split("@"), shot = shots.find((s) => s.name === name), t = at ? +at : shot.seconds / 2;
      draw(shot, t);
      await send("still", `name=${name}@${t.toFixed(2)}`);
    }
  }
  if (ask.get("film")) {
    const only = ask.get("film") === "all" ? shots : shots.filter((s) => ask.get("film").split(",").includes(s.name));
    let begin = 0;
    const plan = only.map((s) => {  // Which moment of the attempt is on screen, 200 times a second, for the sound.
      const at = begin;
      begin += s.seconds;
      return { name: s.name, start: at, seconds: s.seconds, clip: s.clip, title: s.title, times: s.time ? Array.from({ length: Math.ceil(s.seconds * 200) + 1 }, (_, i) => s.time(i / 200)) : null };
    });
    await fetch("/plan", { method: "POST", body: JSON.stringify(plan) });
    const part = +(ask.get("part") ?? 0), parts = +(ask.get("parts") ?? 1), frames = Math.round(begin * FPS);
    for (let i = Math.round(frames * part / parts); i < Math.round(frames * (part + 1) / parts); i++) {
      const t = i / FPS, k = plan.findLastIndex((s) => t >= s.start - 1e-9);
      draw(only[k], t - plan[k].start);
      const blob = await new Promise((r) => film.toBlob(r, "image/jpeg", .95));
      await fetch(`/frame?i=${i}`, { method: "POST", body: blob });
    }
  }
  await fetch("/done", { method: "POST" });
} catch (e) {
  await fetch("/failed", { method: "POST", body: String(e.stack ?? e) });
}
