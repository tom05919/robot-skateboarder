import { loadShapes } from "./stage.js";
import { loadClips } from "./clips.js";
import { replay } from "./replay.js";
import { hero } from "./hero.js";
import { live } from "./live.js";
import { training, results } from "./story.js";

const links = [...document.querySelectorAll(".links a")], toggle = document.querySelector(".menu-toggle");
const expanded = (on) => toggle.setAttribute("aria-expanded", String(on));
toggle.onclick = () => expanded(toggle.getAttribute("aria-expanded") !== "true");
document.addEventListener("click", (e) => {
  if (!toggle.contains(e.target)) expanded(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
    expanded(false);
    toggle.focus();
  }
});
const menu = document.querySelector(".menu");
function mark() {
  menu.classList.toggle("solid", scrollY > 34);
  const active = links.find(a => {
    const r = document.querySelector(a.hash).getBoundingClientRect();
    return r.top <= innerHeight * .35 && r.bottom > innerHeight * .35;
  });
  for (const a of links) {
    if (a === active) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  }
}
addEventListener("scroll", mark, { passive: true });
mark();

const crowd = document.querySelector("#crowd"), film = document.querySelector("#film");
let autoplay = !matchMedia("(prefers-reduced-motion: reduce)").matches;
function play() {
  if (!crowd.src) crowd.src = "./media/crowd.mp4";
  crowd.play().catch(() => { crowd.controls = true; });
}
film.onclick = () => {
  autoplay = crowd.paused;
  if (autoplay) play();
  else crowd.pause();
};
crowd.onplay = crowd.onpause = () => {
  film.querySelector("use").setAttribute("href", crowd.paused ? "#play" : "#pause");
  film.setAttribute("aria-label", crowd.paused ? "Play video" : "Pause video");
};
new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) crowd.pause();
  else if (autoplay) play();
}, { threshold: .2 }).observe(crowd);

results();
const base = `${import.meta.env.BASE_URL}data/`;
try {
  await Promise.all([loadShapes(base), loadClips(base)]);
  hero();
  replay();
  training();
  live(base);
} catch (error) {
  console.warn("Interactive skating unavailable", error);
  document.body.classList.add("no-3d");
  document.querySelector("#skate .section-head p").textContent = "The interactive playground needs WebGL 2. You can still explore the test results and watch the group skate below.";
  document.querySelector("#verdict").textContent = "3D unavailable. Enable WebGL 2 and reload to play.";
}
