# The website

Every picture is drawn live from recorded attempts, and the playable part runs the trained policy, MuJoCo 4.2 and the project's own scorer in the browser. Nothing here is published yet.

```bash
npm install --prefix site
npm run --prefix site dev
```

Rebuild the data from the repository root after changing the policy, the model or the clips:

```bash
.venv/bin/python site/tools/pack.py runs/m6/final/policy.npz
.venv/bin/python site/tools/shapes.py && npm run --prefix site shapes
PYTHONPATH=. python site/tools/attempts.py runs/m6/final/policy.pt runs/m6/down_k/last.pt   # In the scoring environment.
```

`pack.py` checks that the smaller physics file moves exactly like the real model, and `shapes.mjs` that the site's joint math matches MuJoCo. `src/judge.js` is a port of `src/events.py`. It agreed with it on 180 of 180 recorded flatground attempts on 2026-12-30. With stairs, running the same 64 attempts in both agreed on 62. The two that differed were landings on the edge, where a nudge of one ten-millionth in the starting pose also changes the answer in Python.

**Stairs** use the project's own model, with a longer platform so the robot can roll on it until someone picks a trick. The page watches the board and gives the cue at the right moment, exactly as `src/skate.py` does in the tests. The results wall is typed into `SCORES` in `src/story.js`, from the official test in TRAINING_LOG.md. The crowd video still shows the flatground policy from before the stairs.

**Before publishing**, the owner has to clear the April board graphic in `public/data/deck.webp`. "The first humanoid tre flip we could find" rests on a search from 2026-12-30, so check again.

**The layout**, after the owner's feedback on 2026-12-30: full scenes only for the opening, the playable part and the crowd. In between, one idea per screen, robots standing directly on the page, short text and plenty of empty space. The owner had the limbo landing section removed.
