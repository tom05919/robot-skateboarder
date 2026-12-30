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
  ["unaided", "No practice", "Planned motor commands, never corrected"],
  ["at586", "3 hours", "Can't stand on the board yet"],
  ["at983", "6 hours", "Jumps without hitting the tail"],
  ["at1392", "8 hours", "First real pop, half a rotation"],
  ["at2492", "14 hours", "Nearly all the way round"],
  ["at4154", "1 day", "Lands it, then falls"],
  ["at8695", "2 days", "Rides away, leaning back"],
  ["tre", "8.5 days", "The policy on this page"],
];

const MOMENTS = [[0.4, "Ride"], [1.38, "Crouch"], [1.7, "Pop"], [1.78, ""], [1.88, "Flip"], [1.98, ""], [2.1, "Catch"], [2.4, "Land"], [3.2, "Ride away"]];

// Every try in one picture: down the page is more practice, across it is one trick.
export function rows() {
  const home = document.querySelector("#rows"), heads = Object.assign(document.createElement("div"), { className: "moments" });
  home.append(heads);
  const narrow = () => innerWidth < 740, shown = () => (narrow() ? [0, 2, 4, 6, 8] : MOMENTS.map((_, i) => i));
  const label = () => (heads.innerHTML = `<span></span>${shown().map((k) => `<span>${MOMENTS[k][1]}</span>`).join("")}`, heads.style.setProperty("--shots", shown().length));
  label();
  addEventListener("resize", label);
  for (const [name, practice, what] of TRIES) {
    const row = Object.assign(document.createElement("div"), { className: "try" }), canvas = document.createElement("canvas"), words = document.createElement("div");
    words.append(Object.assign(document.createElement("h3"), { textContent: practice }), Object.assign(document.createElement("p"), { textContent: what }));
    row.append(words, canvas);
    home.append(row);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${practice}: ${what}`);
    let picture;
    whenSeen(row, () => {
      const list = shown(), gap = 1.5;
      if (!picture || picture.shots !== list.length) {
        picture = new Picture(canvas, { shadow: 7.5, plain: true });
        picture.shots = list.length;
        const riders = new Riders(picture.scene, list.length), c = clip(name);
        list.forEach((k, i) => {
          const q = c.pose(MOMENTS[k][0]);
          riders.place(i, q, [(i - (list.length - 1) / 2) * gap - (q[0] + q[13]) / 2, -0.8 * (q[1] + q[14]) / 2]);
        });
      }
      const wide = canvas.clientWidth / canvas.clientHeight;
      picture.look([0, 0], { distance: 26, height: 4.2, angle: -90, fov: (2 * Math.atan((list.length * gap) / wide / 2 / 26) * 180) / Math.PI, aim: 0.6 });
      picture.draw();
    });
  }
}

export function contact() {
  const c = clip("judge"), small = innerWidth < 740, from = small ? 0 : -20, to = small ? 180 : 240, W = small ? 440 : 760, left = small ? 84 : 96, x = (ms) => left + ((ms - from) / (to - from)) * (W - left - 8), feet = [["Front foot", c.off.front], ["Back foot", c.off.rear]];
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
      picture = new Picture(canvas, { shadow: 5, plain: true });
      const steps = [0, 6, 12, 18, 24, 32], real = new Riders(picture.scene, steps.length), guess = new Riders(picture.scene, steps.length, 0x1f86d6), c = clip("tre"), g = clip("imagined");
      steps.forEach((k, i) => {
        const x = (i - (steps.length - 1) / 2) * 1.15, q = c.pose((g.start + k) / 50), shift = [x - q[0], -q[1]];
        real.place(i, q, shift);
        const p = g.pose(k / 50);
        guess.place(i, p, [shift[0] + g.offset[0], shift[1] + g.offset[1] - 0.02]);
      });
    }
    const wide = canvas.clientWidth / canvas.clientHeight, narrow = innerWidth < 740;
    picture.look([0, 0], { distance: 10, height: 1.7, angle: -91, fov: (2 * Math.atan((narrow ? 7 : 8.6) / wide / 2 / 10) * 180) / Math.PI, aim: 0.8 });
    picture.draw();
  });
}

const SCORES = [["Tre flip", "", 99], ["Tre flip", ", disturbed", 82], ["Ollie", "", 100], ["Ollie", ", disturbed", 98]];

export function boards() {
  const deck = (x, y, up) => `<g transform="translate(${x} ${y}) scale(1 ${up ? 1 : -1})"><path d="M-8.4-4.2q1.6 2.6 3.6 2.6h9.6q2 0 3.6-2.6" fill="none" stroke="${up ? "var(--board)" : "var(--ink)"}" stroke-width="2.3" stroke-linecap="round"/><circle cx="-4.2" cy="2" r="1.7" fill="${up ? "var(--paper)" : "var(--ink)"}"/><circle cx="4.2" cy="2" r="1.7" fill="${up ? "var(--paper)" : "var(--ink)"}"/></g>`;
  document.querySelector("#boards").innerHTML = SCORES.map(([trick, how, won]) => {
    const across = 20, down = 100 / across;
    return `<div class="score"><p><span class="count">${won} of 100</span>${trick}${how}</p><svg viewBox="0 0 ${across * 23} ${down * 21}" role="img" aria-label="${won} landed, ${100 - won} missed">${Array.from({ length: 100 }, (_, i) => deck(11.5 + (i % across) * 23, 10 + Math.floor(i / across) * 21, i < won)).join("")}</svg></div>`;
  }).join("");
}
