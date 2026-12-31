# A G1 ollie with a small feedback controller

[Watch one simulated attempt](../../runs/heuristic_ollie/ollie.mp4) · [Controller](policy.py) · [Trials](paired.csv) · [Fresh trials](fresh.csv)

The question behind this experiment is whether a small program can produce the same ollie as the project's BlinkMimic policy. Jiayi Weng's [article and reproduction appendix](https://trinkle23897.github.io/beating-neural-nets/) and [pen-spinning post](https://x.com/Trinkle23897/status/2137789994047852852) inspired the experiment. The useful idea here was to watch the simulator, identify a failure and change the control law. Balancing a free rider adds a problem the fixed wrist didn't have.

## Single-file version

[tiny.py](tiny.py) is the entire **995-byte policy**, including the constants and final newline. [Watch the tiny controller](../../runs/heuristic_ollie/tiny.mp4). It only imports NumPy. The simulator, initial conditions and scorer remain outside the file for both controllers.

Call `ollie(q, v, w, g, t)` at 50 Hz with NumPy arrays for the 29 joint angles and speeds, three-axis pelvis gyro and gravity direction in the pelvis frame. Use radians and seconds. The integer tick `t` is negative while waiting and starts at zero on the cue. The result is 29 position targets in actuator order. The simulator applies the same joint limits to both controllers.

The printable string has 609 bytes. In order, it holds 29 riding targets, 30 output coefficients, 70 input coefficients and 32 sets of 15 jump targets. The other 386 bytes implement the controller. Two changes saved most of the space.

* **Balance.** I kept the two largest singular components of the original balance matrix after scaling the velocity columns by six. Each balance correction uses two weighted sums of tilt, joint and gyro readings. Only the legs and waist need active corrections. The bias terms fold in the normal crouch, so the file needs no separate reference pose for the sensors.
* **Jump.** From ticks 45 through 76 the controller follows a timed sequence with no sensor corrections. Each record stores 12 leg commands, one mirrored arm angle and two waist angles. When rounding to steps of 1/21 radian, I carried 70% of each rounding error into the next tick. Feedback resumes at tick 77. The post-landing tilt adjustment starts at tick 86.

This is a compression of the larger heuristic. I screened quantization choices on the default start, six speed and cue combinations and development starts 0–15. The simulator never overwrites the rider or board state during a scored attempt. The first clip uses the default start and slows down at the pop.

```bash
wc -c experiments/heuristic_ollie/tiny.py
.venv/bin/python -m experiments.heuristic_ollie.evaluate --tiny
.venv/bin/python -m experiments.heuristic_ollie.preview --tiny
.venv/bin/python -m experiments.heuristic_ollie.rolling --tiny > runs/tiny-rolling.csv
.venv/bin/python -m experiments.heuristic_ollie.evaluate --tiny --pairs 100 --out runs/tiny-paired.csv
.venv/bin/python -m experiments.heuristic_ollie.evaluate --tiny --first 100 --pairs 32 --out runs/tiny-fresh.csv
```

The two `--pairs` commands draw only initial states from the M4 checkpoint. They run the tiny policy on the same tests as the original results below.

| Trials | Tiny passes | Tiny also up at 5 s | Original passes | Original also up at 5 s |
| --- | ---: | ---: | ---: | ---: |
| [Fixed stance, random speed and wait](tiny_rolling.csv) | 32/32 | 29/32 | 32/32 | 32/32 |
| [Normal, 400–499](tiny_paired.csv) | 6/100 | 1/100 | 20/100 | 10/100 |
| [Disturbed, 500–599](tiny_paired.csv) | 3/100 | 0/100 | 4/100 | 0/100 |
| [Normal, 100–131](tiny_fresh.csv) | 1/32 | 1/32 | 10/32 | 4/32 |
| [Disturbed, 132–163](tiny_fresh.csv) | 0/32 | 0/32 | 2/32 | 0/32 |

Fixed-stance median clearance dropped from 16.59 cm to 16.17 cm. The main weakness is initiating the pop from a different stance. On the first 100 normal starts the scorer found no correctly timed tail strike 46 times. The next experiment would trade some timed commands for a sensor-triggered rear-leg push within the same byte limit.

## Try it

From the project root, use the existing Python environment and G1 model. The first three commands work without a neural checkpoint.

```bash
.venv/bin/python -m experiments.heuristic_ollie.evaluate
.venv/bin/python -m unittest experiments.heuristic_ollie.test_policy
.venv/bin/python -m experiments.heuristic_ollie.preview
.venv/bin/python -m experiments.heuristic_ollie.rolling > runs/rolling-check.csv
```

The preview uses the default attempt. It slows down at the pop and has no overlays. The scorer runs on the original simulated motion. MuJoCo needs graphics access for rendering. The controller plus its tables occupy **13,704 bytes** on disk, counting all of `policy.py` and `gains.npz`. This excludes Python, NumPy, the simulator and its reset state. For the default run the tail hits, the deck clears 16.56 cm, and the board is airborne for 179 ms. The robot stays up through the end of the five-second check.

## What moves the board

The controller computes 29 joint position targets at 50 Hz. MuJoCo runs the torque-limited motors, contacts, loose wheels and sprung trucks at 1,600 Hz. The inputs are joint angles and rates, gyro, gravity direction and time since the cue. There is no measured board state, root translation, contact signal, global heading, network, simulator rollout or language model inside the controller. The tests change the hidden state while holding the sensor readings fixed and verify all 155 commands stay identical.

1. **Ride.** A linear regulator corrects small errors around a loaded crouch. Holding the raw stance angles alone causes a slow lean that becomes a fall.
2. **Pop.** After the cue, balance another 0.9 s. Then dip, push through the front leg, unload it and snap the rear leg down. A simultaneous push made the robot jump without bringing the deck along.
3. **Level and catch.** Sweep the front leg forward as the rear knee tucks. Otherwise the nose keeps climbing. Over 34 ticks the program applies 18 sets of linear corrections to the leg commands, each limited to 0.15 radians. The arms spread during the pop.
4. **Ride away.** Once the feet have had time to settle, the controller estimates the change in sole pitch from pelvis tilt and both leg chains. It allows some tilt while damping body sway. This is a timed switch. The robot has no touchdown sensor.

## How the program was found

Only the simulator's rolling initial conditions were reused from M4. The nominal pose is the project's existing ollie setup, stored as two arrays in `start.npz`. The wider tests use the exact stored reset states. The stance has that shared provenance. The controller was developed without using the human motion sequence, neural actions or weights, or M4 reward function.

The first commands were hand-built bends and extensions with gravity compensation. I varied the timing, then searched changes to the leg and waist targets at seven instants. Each round perturbed the controls, simulated the candidates, ranked them and blended the better candidates. My offline cost favored an early tail strike, clearance of the low end of the board, low unwanted roll, centered feet and a balanced landing. It could inspect the simulation during development. All reported attempts use the independent project scorer.

[targets.csv](targets.csv) saves the selected 34 commands at full precision before packing. Each row has the 12 leg targets in actuator order, waist roll and pitch, and left shoulder roll. Right shoulder roll is mirrored. Other commands hold their riding values. This file includes the search result. Rebuilding starts from it and does not repeat the manual edits or candidate selection.

[fit.py](fit.py) computes the riding gains, then perturbs the legs in batches of simulated approaches. For each phase it measures how command changes influence the next state and uses regularized least squares to estimate how much to correct from available sensors. The calibration uses the nominal setup plus development starts 0–31. All gains are stored as signed bytes with scale factors. The rebuild reproduced all eight arrays exactly on this Mac.

## Reproduce the comparison

The following commands require the project's local `runs/m4/ollie_policy.npz` at iteration 2874. Only the baseline calls the network. Fitting and resetting the code policy read only the starting state arrays. Keep the output paths separate from the frozen records.

```bash
.venv/bin/python -m experiments.heuristic_ollie.fit runs/ollie-refit.npz
.venv/bin/python -m experiments.heuristic_ollie.evaluate --first 400 --pairs 100 --out runs/ollie-pairs.csv
.venv/bin/python -m experiments.heuristic_ollie.evaluate --first 100 --pairs 32 --out runs/ollie-fresh.csv
```

[Scoring](../../src/events.py) requires a tail strike, flight, catch and a continuous one-second ride. The additional `still_up` column follows M4. It requires a pass and no foot or body ground contact through five seconds after scheduled landing. It does not certify uninterrupted wheel and foot contacts throughout those five seconds. Counts include all starts. Because the scorer picks the longest flight, the clearance field on a failed trial can describe a runaway deck.

[Speed and cue](rolling.csv) vary rolling speed from 1 to 1.4 m/s and wait from 0 to 4 s with a fixed stance. Normal paired trials also vary the initial stance, lean and joint state. Disturbed trials add a shove, sensor noise and variations in shoe friction, truck stiffness and motor gains. Both controllers use the same start, cue and disturbance draws per pair. The simulation uses ideal measurements in the normal condition. No hardware test has been performed.

## Results and handoff

Each cell gives the number of ollies passing the official scorer and then the number still up at five seconds.

| Setup | Starts | Code | BlinkMimic |
| --- | ---: | ---: | ---: |
| Same stance, speed and cue varied | 32 | 32 / 32 | Untested |
| Normal, indices 400–499 | 100 | 20 / 10 | 99 / 99 |
| Disturbed, indices 500–599 | 100 | 4 / 0 | 95 / 95 |
| Fresh normal, indices 100–131 | 32 | 10 / 4 | 32 / 32 |
| Fresh disturbed, indices 132–163 | 32 | 2 / 0 | 31 / 31 |

The first version used the same balance rule before and after jumping. On indices 400–499 it passed 22 and stayed up on just one. I used that result to revisit the landing, testing changes on 48 development starts and variations of the standard stance. The revised rule traded two immediate passes for nine more sustained rides. The first three rows are retests. I froze the revision before running the final two rows, which are fresh for this experiment.

This controller is useful when the feet start in the right place. Median clearance in the fixed-stance trials was 16.59 cm. At varied stances it frequently misses the tail strike or fails to ride away, and the network remains the more reliable controller. Next, use leg angles during the dip to adapt the timing of the back foot's push and measure tail strikes on new starts. Keep the learned policy for the main demo.
