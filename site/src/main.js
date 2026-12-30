import { loadShapes } from "./stage.js";
import { loadClips } from "./clips.js";
import { hero } from "./hero.js";
import { boards, contact, dream, lean, rows } from "./story.js";
import { live } from "./live.js";

const base = `${import.meta.env.BASE_URL}data/`;
await Promise.all([loadShapes(base), loadClips(base), document.fonts.ready]);
hero();
rows();
lean();
contact();
dream();
boards();
live(base);
const crowd = document.querySelector("#crowd");
new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) return crowd.pause();
  if (!crowd.src) crowd.src = "./media/crowd.mp4";
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) crowd.play().catch(() => {});
}, { threshold: 0.3 }).observe(crowd);
