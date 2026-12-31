import { Quaternion, MathUtils } from "three";
import { clip } from "./clips.js";
import { Picture, Riders } from "./stage.js";

const TRIES = [
  ["unaided", "No practice", "The G1 follows the planned motion without making corrections."],
  ["at586", "3 hours", "Watch the G1 shift its weight as the board rolls forward."],
  ["at983", "6 hours", "The G1 jumps and the board lifts off the ground."],
  ["at1392", "8 hours", "The tail pops and the board spins halfway around."],
  ["at2492", "14 hours", "The board almost makes it all the way around."],
  ["at4154", "1 day", "The G1 catches the board. This version landed 10 of 20 practice attempts."],
  ["at8695", "2 days", "The G1 rides away. This version landed 54 of 60 practice tre flips."],
  ["tre", "17 days", "The G1 catches the board with both feet, absorbs the landing and rolls away upright."],
];

// Extract a photo sequence from one attempt. Spread the shots out so each pose is readable.
export function training() {
  const canvas = document.querySelector("#sequence"), stages = document.querySelector("#stages");
  const play = document.querySelector("#advance"), caption = document.querySelector("#attempt");
  const picture = new Picture(canvas, { shadow: 5, plain: true }), riders = new Riders(picture.scene, 6);
  let index = TRIES.length - 1, visible = false, timer;

  function draw() {
    if (!visible) return;
    const [id] = TRIES[index], c = clip(id);
    const width = canvas.clientWidth, count = width < 540 ? 3 : width < 880 ? 4 : 6;
    const times = c.fell && c.fell < 1 ? [.05, .38, .58, .72, .86, 1.21] : [1.38, 1.7, 1.81, 1.94, 2.16, 3.65];
    const frames = count === 6 ? times : count === 4 ? [times[0], times[2], times[3], times[5]] : [times[0], times[2], times[5]];
    const gap = 1.46, aspect = width / canvas.clientHeight;
    frames.forEach((t, i) => {
      const q = c.pose(t);
      riders.place(i, q, [(i - (count - 1) / 2) * gap - q[13], -q[14]]);
    });
    for (let i = count; i < riders.count; i++) riders.hide(i);
    picture.look([0, 0], { distance: 22, height: 3.5, aim: .68,
      fov: 2 * Math.atan(Math.max(1.75, count * gap / aspect) / 44) * 180 / Math.PI });
    picture.draw();
  }

  function show(i) {
    index = i;
    const [, time, what] = TRIES[i];
    [...stages.children].forEach((button, n) => button.setAttribute("aria-pressed", n === i));
    caption.innerHTML = `<strong>${time}</strong>${what}`;
    canvas.setAttribute("aria-label", time + ". " + what);
    draw();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      canvas.animate([{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0)" }], { duration: 520, easing: "ease-out" });
    }
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    play.setAttribute("aria-label", "Play training progression");
    play.querySelector("use").setAttribute("href", "#play");
  }
  TRIES.forEach(([, time], i) => {
    const button = document.createElement("button");
    button.textContent = time;
    button.onclick = () => { stop(); show(i); };
    stages.append(button);
  });
  play.onclick = () => {
    if (timer) return stop();
    play.setAttribute("aria-label", "Pause training progression");
    play.querySelector("use").setAttribute("href", "#pause");
    if (index === TRIES.length - 1) show(0);
    timer = setInterval(() => {
      show(index + 1);
      if (index === TRIES.length - 1) stop();
    }, 2300);
  };
  new ResizeObserver(draw).observe(canvas);
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible) show(index);
    else stop();
  }).observe(canvas);
  prediction();
}

// One open-loop test. Both recordings use the same commands after the initial state.
function prediction() {
  const sim = clip("tre"), model = clip("imagined");
  const canvas = document.querySelector("#prediction"), step = document.querySelector("#model-step");
  const play = document.querySelector("#model-play"), time = document.querySelector("#model-time");
  const position = document.querySelector("#position-gap"), rotation = document.querySelector("#rotation-gap");
  const picture = new Picture(canvas, { plain: true, shadow: 3 }), riders = new Riders(picture.scene, 2);
  const orientation = q => new Quaternion(q[4], q[5], q[6], q[3]).normalize();
  let timer;

  function draw() {
    const i = step.valueAsNumber, actual = sim.pose((model.start + i) / 50), predicted = model.pose(i / 50);
    // Each clip stores horizontal positions relative to its own starting point.
    const x = model.offset[0] - actual[0], y = model.offset[1] - actual[1];
    const gap = Math.hypot(predicted[0] + x, predicted[1] + y, predicted[2] - actual[2]);
    const angle = orientation(actual).angleTo(orientation(predicted));
    position.textContent = Math.round(gap * 1000) + " mm";
    rotation.textContent = Math.round(MathUtils.radToDeg(angle)) + "°";
    time.textContent = i * 20 + " / " + step.max * 20 + " ms";
    step.setAttribute("aria-valuetext", i * 20 + " milliseconds");
    step.style.setProperty("--progress", 100 * i / step.max + "%");

    const aspect = canvas.clientWidth / canvas.clientHeight, span = Math.max(3.2, aspect * 1.8);
    riders.place(0, actual, [-span / 4 - actual[0], -actual[1]]);
    riders.place(1, predicted, [span / 4 + x, y]);
    picture.look([0, 0], { distance: 40, height: 6, aim: .75,
      fov: 2 * Math.atan(span / aspect / 80) * 180 / Math.PI });
    picture.draw();
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    play.setAttribute("aria-label", "Play prediction comparison");
    play.querySelector("use").setAttribute("href", "#play");
  }
  step.oninput = () => { stop(); draw(); };
  play.onclick = () => {
    if (timer) return stop();
    if (step.value === step.max) step.value = step.min;
    play.setAttribute("aria-label", "Pause prediction comparison");
    play.querySelector("use").setAttribute("href", "#pause");
    draw();
    timer = setInterval(() => {
      step.stepUp();
      draw();
      if (step.value === step.max) stop();
    }, 100);
  };
  new ResizeObserver(draw).observe(canvas);
}

// Official test, TRAINING_LOG.md. Each pair is [standard, disturbed] per 100 starts.
const SCORES = {
  Ollie: [[100, 97], [100, 99], [99, 93], [97, 90]],
  "Tre flip": [[98, 87], [92, 73], [98, 86], [94, 82]],
};

export function results() {
  const chart = document.querySelector("#scores");
  for (const terrain of ["Flat", "1 stair", "2 stairs", "3 stairs"]) {
    const row = document.createElement("div");
    row.className = "score";
    row.innerHTML = `<span>${terrain}</span>`;
    for (const trick of Object.keys(SCORES)) {
      row.innerHTML += `<div><span class="hidden">${trick}</span><b></b><output></output></div>`;
    }
    chart.append(row);
  }
  function update() {
    const test = Number(document.querySelector("input[name=test]:checked").value);
    let total = 0;
    [...chart.children].forEach((row, i) => {
      row.querySelectorAll("div").forEach((bar, j) => {
        const n = Object.values(SCORES)[j][i][test];
        total += n;
        bar.querySelector("b").style.setProperty("--value", n + "%");
        bar.querySelector("output").value = n;
      });
    });
    document.querySelector("#total").textContent = total + " of 800";
    document.querySelector("#conditions").textContent = test ?
      "With a shove, noisy sensors and changes to the board and motors, the one-stair tre flip gave it the most trouble." :
      "The G1 landed every flat-ground ollie. Even down three stairs, it landed 94 of 100 tre flips.";
  }
  document.querySelectorAll("input[name=test]").forEach(input => input.onchange = update);
  update();
  const observer = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    chart.classList.add("visible");
    observer.disconnect();
  }, { threshold: .2 });
  observer.observe(chart);
}
