// The opening: one real tre flip as a photo sequence, taken as the robot goes by.
import { clip } from "./clips.js";
import { Picture, Riders } from "./stage.js";

// The board's underside faces the camera from 1.76 to 1.80 s, so two shots are taken there.
const SHOTS = [1.38, 1.69, 1.758, 1.795, 1.86, 1.93, 2.0, 2.09, 2.28, 3.2], GAP = 0.8, ACROSS = 13.2, WORD = "tre flip";

// Where the robot is drawn at time t. A trick covers less ground than a robot is wide, so the shots are spread out evenly.
const place = (t) => {
  let i = 0;
  while (i < SHOTS.length - 2 && t > SHOTS[i + 1]) i++;
  return (i + (t - SHOTS[i]) / (SHOTS[i + 1] - SHOTS[i]) - (SHOTS.length - 1) / 2) * GAP;
};

export function hero() {
  const c = clip("tre"), picture = new Picture(document.querySelector("#hero"), { shadow: 6.5 }), riders = new Riders(picture.scene, SHOTS.length + 1), scrub = document.querySelector("#scrub");
  for (const lines of picture.spot.marks) lines.visible = false;  // They would run through the headline.
  const first = 0.75, last = SHOTS.at(-1), word = document.querySelector("#spin");
  const letters = [...WORD].map((x) => {
    const s = Object.assign(document.createElement("span"), { textContent: x === " " ? "\u00a0" : x });
    word.append(s);
    return s;
  });
  let shot = new Array(SHOTS.length).fill(null);

  const show = (t, moving) => {
    SHOTS.forEach((at, i) => {
      const on = t >= at - 1e-6;
      if (shot[i] === on) return;
      shot[i] = on;
      if (!on) return riders.hide(i);
      const q = c.pose(at);
      riders.place(i, q, [place(at) - q[0], -q[1]]);
    });
    const live = moving && t < last - 0.01;
    if (live) {
      const q = c.pose(t);
      riders.place(SHOTS.length, q, [place(t) - q[0], -q[1]]);
    } else riders.hide(SHOTS.length);
    // Each letter is as wide as the board would look, one after another, as it turns.
    const { clientWidth: w, clientHeight: h } = picture.canvas, narrow = w < 620, across = w > 1.2 * h ? ACROSS : 10.2;
    letters.forEach((s, i) => {
      const p = Math.min(Math.max((t - 1.74 - i * 0.022) / 0.3, 0), 1);
      s.style.fontStretch = `${(50 + 60 * Math.abs(Math.cos(2 * Math.PI * (p * p * (3 - 2 * p))))).toFixed(0)}%`;
    });
    picture.look([narrow ? place(Math.max(t, SHOTS[0])) * 0.94 : 0.1, 0], narrow ? { distance: 9.5, height: 1.8, angle: -92, fov: 33, aim: -0.55 } : { distance: 11.4, height: 2.05, angle: -93, fov: (2 * Math.atan((across * h) / w / 2 / 11.4) * 180) / Math.PI, aim: 0.5 + ((across * h) / w) * 0.03 });
    picture.draw();
  };

  const value = () => first + (scrub.value / 1000) * (last - first);
  let playing = 0;
  scrub.addEventListener("input", () => {
    cancelAnimationFrame(playing);
    show(value(), true);
  });
  addEventListener("resize", () => show(value(), true));
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return show(last, false);
  let begin = null;
  const roll = (now) => {
    begin ??= now;
    // Slow through the flip, quicker on either side of it.
    const s = (now - begin) / 1000, t = s < 0.6 ? first + s * 1.55 : s < 2.5 ? 1.68 + (s - 0.6) * 0.24 : 2.136 + (s - 2.5) * 0.9;
    scrub.value = ((Math.min(t, last) - first) / (last - first)) * 1000;
    show(Math.min(t, last), true);
    if (t < last) playing = requestAnimationFrame(roll);
  };
  show(first, true);
  playing = requestAnimationFrame(roll);
}
