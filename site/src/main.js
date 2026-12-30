import { loadShapes } from "./stage.js";
import { loadClips } from "./clips.js";
import { hero } from "./hero.js";
import { boards, contact, dream, rows, stairs } from "./story.js";
import { live } from "./live.js";

const base = `${import.meta.env.BASE_URL}data/`;
await Promise.all([loadShapes(base), loadClips(base), document.fonts.ready]);
hero();
stairs();
rows();
contact();
dream();
boards();
live(base);

// The menu marks the section being read.
const links = new Map([...document.querySelectorAll(".menu-links a")].map((a) => [document.querySelector(a.getAttribute("href")), a]));
const menu = document.querySelector(".menu"), opening = document.querySelector(".hero");
const mark = () => {
  menu.classList.toggle("solid", opening.getBoundingClientRect().bottom < 60);
  const line = innerHeight * 0.35, now = [...links.keys()].filter((s) => s.getBoundingClientRect().top < line).at(-1);
  for (const [section, a] of links) {
    if (section === now && !a.hasAttribute("aria-current")) {
      a.setAttribute("aria-current", "true");
      a.parentElement.scrollTo({ left: a.offsetLeft - a.parentElement.offsetLeft - 40, behavior: "smooth" });
    } else if (section !== now) a.removeAttribute("aria-current");
  }
};
addEventListener("scroll", mark, { passive: true });
mark();

const crowd = document.querySelector("#crowd");
new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) return crowd.pause();
  if (!crowd.src) crowd.src = "./media/crowd.mp4";
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) crowd.play().catch(() => {});
}, { threshold: 0.3 }).observe(crowd);
