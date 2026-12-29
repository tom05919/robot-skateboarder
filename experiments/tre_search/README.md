# How the tre flip motion was found

Research scripts, kept as they were used on 2026-12-29. They are dense and not covered by tests. The result is `assets/tre_plan.npz`, and `python -m src.tre_plan` replays it. The story, with numbers, is in [TRAINING_LOG.md](../../TRAINING_LOG.md#tre-flip-before-any-training).

Nothing here learns. Each search tries small random changes to the robot's motor targets in MuJoCo, keeps the best, and repeats. The board is moved only by contact.

| File | What it does |
| --- | --- |
| `skater_path.py` | The board's path in two slow-motion clips, read by eye, and a free-flight fit. Writes `path.npz` |
| `scoop.py` | The simulation, the distance from the skaters' path, and the first search, over joints |
| `feet.py` | The search that worked, over foot movements. Scoop and release only |
| `land.py` | Keeps a scoop and searches for the catch, landing and ride-away |
| `judge.py` | Scores the result with `src/events.py`, then again with random nudges |
| `horizon.py` | The video of hundreds of attempts at once. Needs saved attempts in `runs/m5/search/` |
| `wm_lab.py` | Compares ways to train the world model on scoops. Needs a GPU and the training environment |

Run them from this folder.

```bash
cd experiments/tre_search
PY=../../.venv/bin/python
SD=.4 $PY feet.py 3 12 9 best_9.npz                        # seed, minutes, workers, starting scoop
HOR=1.2 $PY land.py feet_3.npz 5 1 8 .18                   # scoop, seed, minutes, workers, seconds after the planned pop
$PY judge.py feet_best3.npz land_8.npz 1.7                 # the approved motion
```
