// Draw the film in a separate headless Chrome, at exact times.
//   node video/render.mjs still "open@1.9,slam1@0.8" [w] [h]          Single frames, to video/out.
//   node video/render.mjs film all [w] [h] [fps] [name] [pages] [fine]      The whole film, to video/out/name.mp4. No sound.
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { serve } from "./vite.mjs";

const here = path.dirname(fileURLToPath(import.meta.url)), out = path.join(here, "out"), PORT = 5217;
const [mode, list, w = 1920, h = 1080, fps = 60, name = "draft", pages = 3, fine = 2] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const frames = path.join(out, `${name}-frames`), parts = mode === "film" ? +pages : 1;
if (mode === "film") fs.rmSync(frames, { recursive: true, force: true }), fs.mkdirSync(frames);
let finish, left = parts;
const done = new Promise((r) => (finish = r)), begun = Date.now();
const server = await serve(PORT, async (what, q, body) => {
  if (what === "still") fs.writeFileSync(path.join(out, `${q.get("name")}.png`), body);
  if (what === "frame") fs.writeFileSync(path.join(frames, `${q.get("i").padStart(5, "0")}.jpg`), body);
  if (what === "plan") fs.writeFileSync(path.join(out, `${name}.json`), body);
  if (what === "failed") console.error(body.toString()), finish(1);
  if (what === "done" && --left === 0) finish(0);
});
// Several pages share the work, each drawing its own stretch of the film.
const open = Array.from({ length: parts }, (_, part) => {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "film-"));
  const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", ["--headless=new", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--no-first-run", "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding", "--hide-scrollbars", `--user-data-dir=${profile}`, `--window-size=${w},${h}`, `http://127.0.0.1:${PORT}/?${mode}=${encodeURIComponent(list)}&w=${w}&h=${h}&fps=${fps}&fine=${fine}&part=${part}&parts=${parts}`], { stdio: "ignore" });
  return { profile, chrome, gone: new Promise((r) => chrome.once("exit", r)) };
});
const limit = setTimeout(() => (console.error("took too long"), finish(1)), mode === "film" ? 3600000 : 100000);
const code = await done;
clearTimeout(limit);
for (const { chrome } of open) chrome.kill();
await Promise.all([...open.map((o) => o.gone), server.close()]);
for (const { profile } of open) fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
if (mode === "film" && !code) {
  const ffmpeg = execFileSync(path.join(here, "../.venv/bin/python"), ["-c", "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"]).toString().trim();
  execFileSync(ffmpeg, ["-v", "error", "-y", "-framerate", fps, "-i", path.join(frames, "%05d.jpg"), "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path.join(out, `${name}.mp4`)]);
}
if (mode === "film" && !code) console.log(`${fs.readdirSync(frames).length} frames in ${((Date.now() - begun) / 1000).toFixed(0)} s`);
process.exit(code);
