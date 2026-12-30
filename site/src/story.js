// The pictures between the opening and the footer. Each is drawn from recorded attempts when it scrolls into view.
import { clip } from "./clips.js";
import { Picture, Riders } from "./stage.js";

function whenSeen(element, draw) {
  let seen = false;
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting) (seen = true), draw();
    else seen = false;
  }, { rootMargin: "200px" }).observe(element);
  let wait;
  addEventListener("resize", () => {
    clearTimeout(wait);
    wait = setTimeout(() => seen && draw(), 120);
  });
}

const TRIES = [
  ["unaided", "No practice", "It plays back the planned motor commands and corrects nothing. It falls before the pop."],
  ["at586", "3 hours", "It still can't stand on the board."],
  ["at983", "6 hours", "It jumps, but never hits the tail on the ground."],
  ["at1392", "8 hours", "Its first real pop. The board only makes it part of the way round."],
  ["at2492", "14 hours", "Nearly all the way round."],
  ["at4154", "1 day", "A full tre flip, and it falls a second after landing."],
  ["at8695", "2 days", "It rides away, leaning like it's under a limbo bar."],
  ["tre", "8.5 days", "The policy on this page."],
];

export function rows() {
  const home = document.querySelector("#rows"), times = [0.3, 0.75, 1.38, 1.7, 1.78, 1.88, 1.98, 2.1, 2.4, 3.2];
  for (const [name, practice, what] of TRIES) {
    const row = Object.assign(document.createElement("div"), { className: "row" }), canvas = document.createElement("canvas"), words = document.createElement("div");
    words.append(Object.assign(document.createElement("h3"), { textContent: practice }), Object.assign(document.createElement("p"), { textContent: what }));
    row.append(canvas, words);
    home.append(row);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${practice}: ${what}`);
    let picture;
    whenSeen(row, () => {
      const narrow = innerWidth < 740, shown = narrow ? [1, 3, 5, 7, 9] : times.map((_, i) => i);
      if (!picture || picture.narrow !== narrow) {
        picture = new Picture(canvas, { shadow: 7 });
        picture.narrow = narrow;
        const riders = new Riders(picture.scene, shown.length), c = clip(name), gap = narrow ? 1.35 : 1.14;
        shown.forEach((k, i) => {
          const q = c.pose(times[k]);
          riders.place(i, q, [(i - (shown.length - 1) / 2) * gap - (q[0] + q[13]) / 2, -0.4 * (q[1] + q[14]) / 2]);
        });
      }
      const wide = canvas.clientWidth / canvas.clientHeight, across = narrow ? 7 : 12.6;
      picture.look([0, 0], { distance: 13, height: 2.5, angle: -92, fov: (2 * Math.atan(across / wide / 2 / 13) * 180) / Math.PI, aim: narrow ? 0.7 : 0.72 });
      picture.draw();
    });
  }
}

export function lean() {
  const scrub = document.querySelector("#lean-scrub"), label = document.querySelector("#lean-time");
  const sides = [["#lean-old", clip("lean")], ["#lean-new", clip("tre")]].map(([id, c]) => {
    const picture = new Picture(document.querySelector(id), { shadow: 3 });
    return { picture, c, riders: new Riders(picture.scene, 1) };
  });
  const draw = () => {
    const after = -0.35 + (scrub.value / 1000) * 2.2;
    for (const { picture, c, riders } of sides) {
      const q = c.pose(c.land + after);
      riders.place(0, q, [-q[13], -q[14]]);
      picture.look([0, 0], { distance: 7.2, height: 1.15, angle: -68, fov: 17, aim: 0.72 });
      picture.draw();
    }
    label.textContent = Math.abs(after) < 0.02 ? "Touchdown" : after < 0 ? `${Math.abs(after).toFixed(1)} seconds before landing` : `${after.toFixed(1)} seconds after landing`;
  };
  scrub.addEventListener("input", draw);
  whenSeen(document.querySelector(".pair"), draw);
}

export function contact() {
  const c = clip("judge"), small = innerWidth < 740, from = small ? 0 : -20, to = small ? 180 : 240, W = small ? 440 : 1200, left = small ? 84 : 118, x = (ms) => left + ((ms - from) / (to - from)) * (W - left - 8), feet = [["Front foot", c.off.front], ["Back foot", c.off.rear]];
  // Lapses under 5 ms are contact flicker, which even the first judge joined up everywhere else.
  const bars = feet.map(([name, off], i) => {
    const y = 58 + i * 74, gaps = off.filter(([a, b]) => b - a >= 5 && b > from && a < to);
    let at = from, out = `<text x="0" y="${y + 28}">${name}</text>`;
    for (const [a, b] of [...gaps, [to, to]]) {
      if (a > at) out += `<rect x="${x(at).toFixed(1)}" y="${y}" width="${(x(a) - x(at)).toFixed(1)}" height="44" fill="var(--ink)" rx="2"/>`;
      at = b;
    }
    return out;
  }).join("");
  const hole = c.off.rear.find(([a, b]) => a < 100 && b > 100);
  document.querySelector("#contact").innerHTML = `<svg viewBox="0 0 ${W} 236" role="img" aria-label="Foot contact after touchdown. The back foot is off the board from ${hole[0].toFixed(0)} to ${hole[1].toFixed(0)} milliseconds, exactly when the first judge looked.">
    <text x="${x(0)}" y="38">${small ? "" : "Touchdown"}</text><line x1="${x(0)}" x2="${x(0)}" y1="46" y2="188" stroke="var(--ink)" stroke-width="2"/>${bars}
    <line x1="${x(100)}" x2="${x(100)}" y1="46" y2="188" stroke="var(--maple)" stroke-width="4"/><text x="${x(100)}" y="38" text-anchor="middle">The first judge looked here</text>
    ${(small ? [50, 100, 150] : [0, 50, 100, 150, 200]).map((t, i, all) => `<text x="${x(t)}" y="218" text-anchor="middle">${t}${i === all.length - 1 ? " ms" : ""}</text>`).join("")}</svg>`;
}

export function dream() {
  const canvas = document.querySelector("#dream");
  let picture;
  whenSeen(canvas, () => {
    if (!picture) {
      picture = new Picture(canvas, { shadow: 5 });
      const steps = [0, 6, 12, 18, 24, 32], real = new Riders(picture.scene, steps.length), guess = new Riders(picture.scene, steps.length, 0x1f86d6), c = clip("tre"), g = clip("imagined");
      steps.forEach((k, i) => {
        const x = (i - (steps.length - 1) / 2) * 1.15, q = c.pose((g.start + k) / 50), shift = [x - q[0], -q[1]];
        real.place(i, q, shift);
        const p = g.pose(k / 50);
        guess.place(i, p, [shift[0] + g.offset[0], shift[1] + g.offset[1] - 0.02]);
      });
    }
    const wide = canvas.clientWidth / canvas.clientHeight, narrow = innerWidth < 740;
    picture.look([0, 0], { distance: 10, height: 1.7, angle: -91, fov: (2 * Math.atan((narrow ? 7 : 8.4) / wide / 2 / 10) * 180) / Math.PI, aim: 0.8 });
    picture.draw();
  });
}

const SCORES = [["Ollie", "from a normal start", 100], ["Ollie", "disturbed and shoved", 98], ["Tre flip", "from a normal start", 99], ["Tre flip", "disturbed and shoved", 82]];

export function boards() {
  const deck = (x, y, up) => `<g transform="translate(${x} ${y}) scale(1 ${up ? 1 : -1})"><path d="M-8.4-4.2q1.6 2.6 3.6 2.6h9.6q2 0 3.6-2.6" fill="none" stroke="${up ? "var(--board)" : "var(--ink)"}" stroke-width="2.3" stroke-linecap="round"/><circle cx="-4.2" cy="2" r="1.7" fill="${up ? "var(--paper)" : "var(--ink)"}"/><circle cx="4.2" cy="2" r="1.7" fill="${up ? "var(--paper)" : "var(--ink)"}"/></g>`;
  document.querySelector("#boards").innerHTML = SCORES.map(([trick, how, won]) => {
    const across = 20, down = 100 / across;
    return `<div class="score"><p><span class="count">${won} of 100</span>${trick}, ${how}</p><svg viewBox="0 0 ${across * 23} ${down * 21}" role="img" aria-label="${won} landed, ${100 - won} missed">${Array.from({ length: 100 }, (_, i) => deck(11.5 + (i % across) * 23, 10 + Math.floor(i / across) * 21, i < won)).join("")}</svg></div>`;
  }).join("");
}
