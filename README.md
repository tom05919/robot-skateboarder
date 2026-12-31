# Robot Skateboarder

Train a simulated Unitree G1 to ollie and tre flip on a freely moving skateboard in MuJoCo. The goal is a skater you can cue while rolling, watch react to a bad setup, and see ride away. The owner skateboards and wants to learn the robotics behind every part of the demo.

**Start with the [implementation plan](IMPLEMENTATION_PLAN.md).** Its [session handoff](IMPLEMENTATION_PLAN.md#session-handoff) records what works, what remains untested, and the next task. See [AGENTS.md](AGENTS.md) for how to work in this repository.

| Core outcome | What you'll see |
| --- | --- |
| Ollie | A real tail pop, a level board in flight, a two-foot landing, and a stable ride away |
| Tre flip | One backside 360° board spin and one kickflip during the same jump, caught and ridden away |
| Interactive demo | Trigger either trick while rolling, perturb the setup, reset, and replay in slow motion |

The plan is to extract rider motion automatically from expert footage, track the deck separately, and adapt the motion to the G1. Test the first ollie reference in a small BlinkMimic pilot. PPO is the fallback if the learned dynamics struggle with the board. Personal video uploads and coaching are reach goals.

## Run it

**The robot lands a learned ollie on cue.** It cannot do a tre flip yet. You need Python 3.12 and a normal CPU. This was tested on an Apple silicon Mac.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.g1
```

The last command downloads the G1 model (about 20 MB) from mjlab into `assets/g1/`. The robot is Unitree's, and [its license](site/public/licenses.txt) covers the copies of its shapes in `site/public/data/`. The trained policy is `runs/m4/ollie_policy.npz`. Git ignores it, so copy it over or train your own.

| Command | What it does |
| --- | --- |
| `.venv/bin/mjpython -m src.skate` | **The demo.** Space cues the ollie, R starts over, S is slow motion, P shoves the rider. Use `python` instead of `mjpython` on Linux. The screen must be awake |
| `.venv/bin/mjpython -m src.skate --policy runs/m6/final/policy.npz` | **Both tricks on flat ground and down 1, 2 and 3 stairs.** T changes trick. Down stairs, press Space before the robot reaches the edge, and the cue is given at the right moment. R starts over |
| `.venv/bin/python -m src.skate --score 100` | Scores 100 normal and 100 disturbed attempts in about a minute |
| `.venv/bin/python -m src.stair_clips runs/m3/ref/cue.npz runs/m5/ref/tre_wait.npz --out runs/m6/ref` | Turns the two flatground target motions into the same tricks down 1, 2 and 3 stairs |
| `.venv/bin/python -m unittest tests.test_stairs` | Checks the stairs, their contacts, the scorer's extra rules and the six target motions. Half of it needs the training environment |
| `.venv/bin/python -m unittest tests.test_board tests.test_ride tests.test_reference tests.test_skate` | Runs 30 tests in about 13 seconds |
| `.venv/bin/python -m src.reference` | Rebuilds the G1 ollie reference from the two skaters' motion |
| `.venv/bin/python -m src.tre_reference` | Rebuilds the 50 Hz G1 tre flip body reference from `assets/human_tre.npz` |
| `.venv/bin/python -m unittest tests.test_tre_reference` | Checks rear ankle extension, forefoot clearance, heelward sweep, catch order, joint limits, self-contact and center of mass |
| `.venv/bin/python -m src.tre_scoop` | Compares untrained motor tracking with imposed rider poses at 1600 and 3200 Hz. The board moves freely in both diagnostics |
| `.venv/bin/python -m src.clip.tre_review` | Renders `runs/m5/review.mp4` from the [three local recordings and extracted tracks](src/clip/README.md#tre-flip) |
| `.venv/bin/python -m src.ride` | M2 checks: standing, rolling, shoves and a plain jump, with a test-only controller |
| `.venv/bin/python -m src.board` | M1 board experiments. Add `--trucks loose` or `--trucks locked` to compare |
| `.venv/bin/python -m src.replay` | Renders the M1 and M2 videos into `runs/` |

The tre flip reference is a pose preview. Its support geometry is available only before release and after landing. Keep `assets/tre.npz` out of the ollie trainer, which expects a board track throughout flight.

The [rear ankle comparison](runs/m5/ankle/rear-ankle.mp4) shows the original and revised references at 20× slow motion. The [full comparison](runs/m5/review.mp4) includes the three source takes. Both videos are local to the extraction machine.

Training needs its own environment with torch 2.9, mujoco 3.11, mujoco-warp 3.11 and warp-lang 1.16. BlinkMimic's environment has all of them.

```bash
python -m src.reference --lead 2.4 --tail 3.2 --out cue.npz
python -m src.train --algo wm --ref cue.npz --smooth 2 --out runs/m4/new --max-minutes 60
python -m src.train.evaluate runs/m4/new/policy.pt --attempts 40
python -m src.train.audit runs/m4/new/policy.pt   # Does the reward punish what the scorer fails?
python -m src.train.export runs/m4/new/policy.pt --out runs/m4/ollie_policy.npz
```

Both tricks on flat ground and down 1, 2 and 3 stairs, in one policy that starts from a trained one. [jobs/stairs.slurm](jobs/stairs.slurm) has the eight target motions and every setting:

```bash
sbatch jobs/stairs.slurm NAME --init runs/m6/mixed2.pt --wm-first 40 --critic-first 160 --pi-lr 1e-4 --keep 1 --vary .25 --shares 1,1,2,2,2,2,2,2 --num-envs 2048 --ema .998
jobs/full_test_all.sh runs/m6/NAME/policy.pt 100 0   # Every trick and stair count, normal and disturbed.
```

The final policy was trained in stages, from an easy ollie to the full one. Training the full one from nothing has not been tried. The [plan](IMPLEMENTATION_PLAN.md) has the results of each milestone and what is still uncertain. [src/clip](src/clip/README.md) explains how the skate clips became a reference.
