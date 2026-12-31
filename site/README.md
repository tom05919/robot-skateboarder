# The website

The cover, trick viewer and training sequences use recorded attempts. The playground runs the trained policy, MuJoCo 4.2 and the project's scorer in the browser. The no-WebGL cover is a still from the same sequence. It is live at <https://tom05919.github.io/tre-flip/>.

```bash
npm install --prefix site
npm run --prefix site dev -- --host 127.0.0.1
```

Open http://127.0.0.1:5199/. Build the static site with `npm run --prefix site build` and check the build with `npm run --prefix site preview -- --host 127.0.0.1`.

- **Cover** — The fisheye replays the recorded three-stair tre flip. A low camera beside the bottom step captures five poses at their recorded positions on desktop. On portrait screens it follows the drop and returns to a close-up of the board. The lens maps angle to distance from the center of the picture, keeping the deck large as it passes the camera. Classic shows ten poses from the flatground tre flip, spaced out for readability.
- **Try it live** — Press T or O, change the stairs and speed, or tap anywhere in the scene for a sideways push. Each tap applies 40 N to the torso for 0.1 simulated seconds. Space and Enter work when the scene has focus. The lens switch changes only the rendering. Resetting the rider cancels a pending attempt and keeps the tally of completed ones.
- **Tricks** — Use the arrows to switch attempts. Drag to rotate the camera, then play or scrub. **Training** compares attempts at different amounts of simulated practice. **Results** switches between standard and disturbed runs.

The playground calls a landing about half a simulated second after touchdown. It allows brief interruptions under 100 ms if contact or forward motion returns. A fall during the rest of the ride-away can still undo that landing. A new tap, reset or trick ends that watch. The official results keep the full 2.5-second ride-away and 50 ms tolerance.

Run `node --test site/tools/landing.test.mjs` from the repository root to check a recovered front-foot bounce and a fall in the browser's MuJoCo build.

To check snapshot timing, scrub the desktop fisheye cover in both directions. Near 32%, 46% and 62%, the rider should leave a still in place as it passes each pose. The earlier poses should stay fixed through touchdown.

At [the world model comparison](http://127.0.0.1:5199/#world-model), scrub the recorded tre flip to 160, 320 and 640 ms. The board position gaps should be 12, 30 and 61 mm, and the rotation gaps 3°, 10° and 8°. Both clips use the same motor commands. The separate comparison of training data comes from the world-model test in `TRAINING_LOG.md`.

Rebuild the data from the repository root after changing the policy, model or clips.

```bash
.venv/bin/python site/tools/pack.py runs/m6/final/policy.npz
.venv/bin/python site/tools/shapes.py && npm run --prefix site shapes
PYTHONPATH=. python site/tools/attempts.py runs/m6/final/policy.pt runs/m6/down_k/last.pt   # In the scoring environment.
```

`pack.py` checks that the smaller physics file moves exactly like the real model, and `shapes.mjs` that the site's joint math matches MuJoCo. `src/judge.js` is a port of `src/events.py`. It agreed with it on 180 of 180 recorded flatground attempts on 2026-12-30. With stairs, running the same 64 attempts in both agreed on 62. The two that differed were landings on the edge, where a nudge of one ten-millionth in the starting pose also changes the answer in Python.

**Stairs** use the project's own model, with a longer platform so the robot can roll on it until someone picks a trick. The page watches the board and gives the cue at the right moment, exactly as `src/skate.py` does in the tests. The chart uses the counts in `SCORES` in `src/story.js`, from the official test in TRAINING_LOG.md. The crowd video still shows the flatground policy from before the stairs.

To refresh the cover stills, let the fisheye replay finish in a 1280 × 800 viewport at 1× device scale. Run this in the browser console, then repeat at 390 × 844. Put both files in `site/public/media/`.

```js
const link = document.createElement("a")
link.href = document.querySelector("#hero").toDataURL("image/webp", 0.92)
link.download = matchMedia("(max-aspect-ratio: 3/4)").matches ? "cover-portrait.webp" : "cover.webp"
link.click()
```

**Publishing.** The site was published on 2026-12-30, with the owner's approval, as a built copy in the `tre-flip/` folder of the `tom05919/tom05919.github.io` repository. The owner's personal page links to it. To update it, run this from `site/`, then commit and push in that repository. Every push needs the owner's approval.

```sh
npx vite build --outDir ~/personal_website/tre-flip --emptyOutDir
```

The build includes [licenses.txt](public/licenses.txt), which holds the notices for the robot model, MuJoCo, mjlab, three.js and the fonts. Add to it when the site uses something new.

The owner confirmed permission to show the April board artwork on 2026-12-30, when asked about the video, and approved publishing the site with it.
