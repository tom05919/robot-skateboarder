# Robot Skateboarder implementation plan

**Build a MuJoCo demo where the user cues an ollie or a tre flip on a rolling skateboard, the G1 reacts to the board every control tick, and the rider lands and rolls away.** Learn how each piece works well enough to explain, debug, and extend it.

[Handoff](#session-handoff) · [Decisions](#what-the-owner-decided) · [Control loop](#how-the-pieces-fit) · [Milestones](#milestones) · [Scoring](#independent-evaluation) · [Compute](#compute-and-project-hygiene) · [Sources](#why-this-plan-uses-these-ideas) · [Reach goals](#reach-goals-after-the-core-demo)

## Session handoff

| Item | Current state |
| --- | --- |
| Snapshot | **M1 to M5 and M8 are done** (2026-12-30). One policy lands ollies and tre flips on flat ground and down 1, 2 and 3 stairs, without ever seeing the board's state. It is `runs/m6/final/policy.pt` and `.npz`, which is `down_k` iteration 5,009. In the [official stairs test](TRAINING_LOG.md#official-stairs-test) it landed 396 of 400 undisturbed ollies and 382 of 400 undisturbed tre flips. With noise, changed physics and shoves it landed 379 and 328 of 400. |
| Next task | The owner approved the [stairs rules](TRAINING_LOG.md#stairs) on 2026-12-30. [The website](site/README.md) is live at <https://tom05919.github.io/tre-flip/>, and [the video](video/README.md) is finished but not posted. Next is the new policy in the default demo. |
| Website cover | The owner chose a low fisheye view of the recorded three-stair tre flip. Classic keeps the flatground sequence. The production build, both lenses, scrubbing and fallback stills were checked in Chrome at desktop and phone sizes. Published on 2026-12-30. |
| Latest evidence | [M1](#m1-results), [M2](#m2-results), [M3 reference](#m3-reference-results) and [M4](#m3-training-and-m4-results) results. Commands are in the README. The current policy and videos are in `runs/m4/final_calm/`, and the first, shaky one in `runs/m4/final/`. Git ignores both. [TRAINING_LOG.md](TRAINING_LOG.md) lists every training run, failed ones included. |
| Compute | Training, scoring, filming and the full tests run on Adroit. [jobs/](jobs/README.md) has the scripts. Prime Intellect: about $12 of a $30 cap for the stairs on 2026-12-30, on the COS597 account. Nothing is running or stored there. |
| Open choices | Regular or goofy, real truck stiffness and board mass distribution, final speed range, and first usable expert clip. Start regular, left foot forward, for initial diagrams if unspecified. Record the actual stance of each clip. |
| Blockers | None. Run `python -m src.train.audit` after changing the scorer, the reward or a copied motion. |

**Suggested first prompt in a fresh session**

> Read AGENTS.md and the M5 section of IMPLEMENTATION_PLAN.md. Reuse the M4 BlinkMimic trainer to learn the complete tre flip from a rolling start. Track backside spin, kickflip, catch, and ride-away separately.

Update this table as work proceeds. For each completed experiment, leave the commit, runnable command, seed, relevant configuration, evidence location, and the next decision. Keep large artifacts outside Git.

## What the owner decided

- **Primary motivation.** Learn practical robotics through a project the owner cares about as a skateboarder. A working, understandable demo matters more than novelty, publishing, or running an algorithm tournament.
- **Core scope.** A full simulated humanoid, a physically independent skateboard, learned ollie and tre flip skills, and an interactive real-time demo that responds to changes while rolling. One policy per trick is fine. A single network is optional.
- **Constraints.** MuJoCo only. No physical humanoid is available. The owner prefers trying BlinkMimic first. Keep compute modest and avoid long queues or paid sweeps until a small run shows progress.
- **Useful intermediate skills.** A kickflip or shove-it can isolate a failure. Either can be skipped if the tre flip progresses directly. Mounting, pushing, steering, switch tricks, trick lines, and autonomous navigation can wait. Start on the board at a supplied forward speed.
- **Learned control only.** A trained policy does all the riding, balancing and tricks in the final product. It must not receive the board's true state from the simulator. The M2 balance controller is a test tool and is never part of the demo, the training data, or a scored attempt.
- **Training references.** Automatically extract poses from expert footage and adapt them to the robot. The owner need not perform or film either trick. Skip building a keyframe editor. Keep manual work to review and small corrections.
- **Reach goals only.** A product for personal video uploads, individual technique analysis, and coaching. Offline extraction of our own training references is part of the core project.

This project is independent of the earlier camera augmentation work. That work varied the appearance of objects the robot often could not interact with. Here the board's motion actually changes what the robot must do. The useful idea carried forward is targeted practice on recoverable mistakes. VLA training, generative imagery, and self-distillation add no required dependency.

**Planning convention.** Milestones, thresholds, timing values, file names, and spending limits below are proposals. Record changes and their reasons. No performance or cost figures are measurements from this repository yet.

## How the pieces fit

```text
User cue + reference phase + recent robot measurements
                      |
                      v
             learned policy (never sees the board's true state)
                      |
              joint targets at 50 Hz
                      |
                      v
          limited PD actuators on the G1
                      |
          MuJoCo contacts and dynamics ----> event log and independent scorer
                      |
               next observation
```

A reference is a guide to posture and timing. A proportional-derivative (PD) controller turns joint targets into motor effort subject to limits. MuJoCo determines the resulting motion through contact, friction, gravity, and inertia. During a scored run, never attach the deck to the feet, set its pose each frame, drive its rotation with a hidden motor, or replay joint positions into the simulator. Resetting into a particular state is allowed for practice and tests.

- Use **native MuJoCo** for local scene development, physics tests, debugging, and the interactive viewer. Use **mjlab and MuJoCo Warp** for batched GPU training. Share the physical model, action order, joint limits, gains, coordinate conventions, and event definitions. Check agreement on short scenarios before trusting transfer between the two.
- Start with a 29-actuator **Unitree G1**. A 50 Hz policy acts every 20 ms. Waterloo used 1,600 Hz physics, equivalent to 32 substeps per action. Treat that as a starting point for contact tests, then profile. Check touchdown timing and rotation at a smaller timestep before reducing cost. [Waterloo study, sections III–IV](https://arxiv.org/html/2612.13867v1)
- Start with joint positions and velocities, gravity direction, torso angular velocity, previous actions, a short history, and a trick command or reference phase. The **policy sees only what the robot could measure**, and never the board's true position, motion, or contacts. The critic and learned dynamics may use board and contact state during training, because both are thrown away afterward. Test this by checking the policy's inputs, not just its description.
- A real-time policy must use fresh state on every tick. A fixed animation that looks good once cannot demonstrate recovery. After feet leave the deck, joint history alone may reveal little about an unexpected change in board motion.

## Milestones

| Step | Deliverable | Decision before moving on |
| --- | --- | --- |
| M1 | Board and contact tests | Does the pop survive a timestep change? |
| M2 | G1 in a rolling stance | Can we initialize without artificial support? |
| M3 | Automatically extract an ollie reference, then run a small pilot | Does the G1 reproduce the visible motion? Can BlinkMimic predict useful contact effects, or should we use PPO? |
| M4 | Learned ollie | Does it leave the ground with the rider and roll away? |
| M5 | Learned tre flip | Does it complete both rotations and a stable catch? |
| M6 | Interactive demo | Do both skills still work in real time under variation? |

### M1 — Build and test the board

**Learn** how contact geometry, mass distribution, friction, timestep, and numerical error affect a pop.

1. Create a minimal local Python environment, pin a working MuJoCo version, and provide a headless test plus optional viewer. Add the actual setup commands to the README once tested. Leave CUDA out of this path.
2. Model the deck as a free body with separate collision surfaces for the upturned tail, middle, and nose. Distinguish collision geometry from appearance. Add wheel axles, free-spinning wheels, and trucks. Start with simple trucks if needed, then add compliant steering before testing lateral disturbances. Document any simplifications. A roughly 0.79 m deck and 2.08 kg complete board are initial estimates from different examples, to be checked for fit. [Darmstadt project](https://aditya.bhatts.org/TheBlindSkateboarder/) · [Waterloo board model](https://arxiv.org/html/2612.13867v1)
3. Mark the nose and one rail with different colors. Define a right-handed frame with +X toward the nose, +Y toward the left rail when facing the nose, and +Z out of the grip side. Log SI units and distinguish board, robot, and world frames. Set and test the intended spin and flip signs for the selected stance.
4. Check a drop onto flat ground, rest, a straight roll, and a tail strike from a simple contact probe. Sweep the probe across the tail to see whether off-center contact produces the expected spin. The probe is a test fixture only. Inspect slipping, tunneling, explosive launches, and unexplained energy gain.
5. Sample contacts at **every physics substep**. Save a small trace and replay the same initial conditions at two timesteps. Compare contact order, height, and rotation. Document differences, especially if a pop disappears.

**Exit check.** The board settles wheels-down, rolls without self-propulsion, and produces a repeatable tail strike and front-end lift from contact. Show the trace alongside slow motion. This validates the board model only. A scripted tre flip is unnecessary here.

#### M1 results

Measured 2026-12-29 with MuJoCo 4.2.0. The tests use no randomness, so there is no seed. Repeating the centered strike gives an identical trace.

**The board.** The owner chose a 7.25 inch deck and 109 trucks with 6.90 inch axles to suit the G1's size. The deck is 29 inches long, the wheels are 50 mm, and the total mass is 1.694 kg. +X points to the nose, +Y to the left rail, and +Z out of the grip. Each truck turns on one tilted, sprung hinge. The owner chose the current tightness, 100 N m/rad with 0.8 damping, which is four times the first guess.

| Check | Result at 1,600 Hz |
| --- | --- |
| Rest and 5 cm drop | Settles on four wheels with no drift |
| Straight roll from 1.5 m/s | Slows to 1.473 m/s over 1.49 m, so it does not push itself |
| Lean, 300 N placed 5 cm off-center | Deck rolls 3.0°, the axles steer 2.1° in opposite directions, and they recenter on release |
| Centered tail strike | Tail hits at 163 ms and the nose rises 38 cm |
| Weak strike | The nose lifts but the tail misses the ground, so nose lift alone does not count as a pop |

**Why the hinge matters.** The same strike, 40 mm left of center, was repeated with three truck settings. A centered strike barely changes between them.

| Trucks | Rear wheels leave the ground | Largest deck roll | Final turn |
| --- | --- | --- | --- |
| Loose, the first guess | 54 ms | 14° | 30° |
| Current, 4x | 37 ms | 9° | 32° |
| Locked | 29 ms | 2° | 8° |

Do not lock the trucks. Off-center loads are what start a tre flip, and locking removes most of that response. This is a downward tap and not a scoop, so it does not show that a tre flip needs flex.

**Timestep.** Use 1,600 Hz. The board alone looks acceptable at 800 Hz, but the simulation becomes unstable at 800 Hz once the G1 is aboard.

| Rate | Centered strike time | Centered nose lift | Off-center strike time | Off-center final turn |
| --- | --- | --- | --- | --- |
| 200 Hz | 230 ms | 32.2 cm | 155 ms | 89° |
| 400 Hz | 153 ms | 40.5 cm | 173 ms | 61° |
| 800 Hz | 161 ms | 38.8 cm | 219 ms | 32° |
| 1,600 Hz | 163 ms | 38.4 cm | 199 ms | 32° |
| 3,200 Hz | 160 ms | 38.9 cm | 194 ms | 32° |
| 6,400 Hz | 158 ms | 39.2 cm | 189 ms | 33° |

The off-center strike time has not fully converged. It still moves about 5 ms each time the step halves, because the tail reaches the ground slowly. Do not rely on strike timing finer than about 10 ms. BlinkMimic's default is 200 Hz, so it must be changed before it can train on this board.

**Still estimates.** Truck pivot angle and stiffness, mass distribution, kick angles, concave, friction, and contact softness. The steering test checks the hinge against HUSKY's published formula using our estimated pivot angle. It does not confirm that the angle matches a real 109.

**Not tested.** Whether a foot-like scoop can reach 360° of spin and 360° of flip in one pop, and whether the same results hold in MuJoCo Warp on a GPU.

### M2 — Put the G1 on the board

**Learn** inverse kinematics, PD control, actuator limits, and the difference between a target and an achieved motion.

- Load a documented [G1 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1). Verify joint names, order, foot collision shapes, torque limits, and compatibility with the chosen training model. Record asset sources and licenses.
- Start in a balanced crouch. Set board and rider to compatible forward velocities at reset and initialize wheel spin consistently. Check for initial foot penetration, slipping, and impulsive launches. A second reset should reproduce the first.
- Inspect joint errors and contacts during a standing hold and slow roll. If a fixed pose is unstable, use a short stabilization reference or simple balance controller before learning a trick. Keep disturbances disabled until the nominal setup works.
- Add a small event monitor for setup, crouch, tail strike, flight, catch, touchdown, and stabilization. Use measured contact transitions with debouncing. Leave room for the scoop and flick to overlap.

**Exit check.** Demonstrate a short balanced hold and a slow rolling start with bounded joint targets and no artificial supports. Save a repeatable initialization for training. Check that an ordinary jump with the board left behind fails the trick scorer.

#### M2 results

Measured 2026-12-29 at 1,600 Hz physics and 50 Hz control. Run `python -m src.ride`.

**The rider.** The G1 comes from mjlab v1.6.2, pinned to one commit, because M3 trains on that robot. It has 33.3 kg, 29 motors, and mjlab's gains and torque limits. It stands in regular stance with each foot over its truck bolts. Only contact connects it to the board. Shoe friction (0.9) is an estimate.

**The controller is a test tool only.** It holds a crouch and adds small corrections from a linear-quadratic regulator. It is not learned, and it reads the full simulator state, including the board. It shows that the robot, board and starting pose can be balanced within the motor limits. It says nothing about how well a trained policy will do. The policy replaces it from M3 on.

| Trial | Result |
| --- | --- |
| Frozen crouch, no feedback | Falls in 1.8 to 2.4 s at every truck setting, locked included |
| Stand for 10 s | Stays on, 13% of motor torque at most |
| Roll at 0.5, 1.0 and 1.5 m/s for 6 s | Stays on |
| Random joint errors up to 3° at the start | 10 of 10 standing, 10 of 10 at 1 m/s |
| Random joint errors up to 6° at the start | 9 of 10 standing, 9 of 10 at 1 m/s |
| Sideways shove for 0.1 s | Survives 60 N standing and 80 N at 1 m/s. The next levels tried, 80 N and 100 N, knock it off |
| Ordinary jump | Feet leave the deck for about 60 ms, the board stays down, and the scorer rejects it |

**Truck tightness barely matters once the robot balances.** From loose to 8x, the results above were nearly the same. The loose trucks survived larger shoves while rolling (100 N toward the toes and 130 N toward the heels, against 80 N at 4x). Nearly locked trucks were worst against sideways shoves, at 40 N. The case for 4x assumed a rigid rider, and the real ankles are too soft for that. Keep 4x for now and compare again when training the ollie.

**The scorer.** It has rejected every simulated attempt so far, correctly. It has accepted only a hand-made recording of an ollie, because no simulated ollie exists. Its limits are proposals. It judges ollies only and cannot yet recognize a tre flip.

**Not tested.** Steering, speeds above 1.5 m/s, uneven ground, sensor noise or delay, a deeper crouch, feet in an ollie or tre flip stance, and MuJoCo Warp.

### M3 — Extract a motion reference from video and test BlinkMimic

**Learn** how imitation guides exploration and where a learned dynamics model can give a controller bad advice.

**First experiment.** Use GVHMR for the rider, GMR to adapt the motion to the G1, and CoTracker for the deck. Convert one clear, full-body ollie clip and inspect it before spending credits on training. This combination is untested on our task.

1. **Select a clip.** Find a usable recording of a skilled skater, preferably with a fixed camera, a slightly oblique side view, the whole body and deck in frame, and an uninterrupted approach and landing. Screen candidates from [SkateboardML's ollie collection](https://github.com/LightningDrop/SkateboardML) for suitability and usage terms. Record source, stance, timestamps, capture rate and playback speed. Check for cuts, speed ramps, and mirrored footage. Use foot close-ups and slow-motion tutorials for cross-checks if the full body or real timing is missing.
2. **Estimate the rider's motion.** Run pretrained [GVHMR](https://github.com/zju3dv/GVHMR) offline to estimate a 3D body sequence from the video. Overlay it on the original clip to catch swapped legs, drifting hips, and missing ankles. Keep original timestamps. No pose-model training is planned.
3. **Track the deck separately.** Try [CoTracker](https://github.com/facebookresearch/co-tracker) to follow visible points near the nose, tail, rails, and trucks. Initialize points on a clear frame if needed. Use the tracks to estimate deck-relative foot placement and time the pop, release, catch, and landing. These are 2D tracks. Flag occluded frames and uncertain depth. Do not infer measured contact forces or a unique 3D deck trajectory from them.
4. **Adapt to the G1.** Start with [GMR's GVHMR-to-robot workflow](https://github.com/YanjieZe/GMR#retargeting-from-gvhmr-to-robot) for the 29-actuator Unitree G1. Map joints by name to the M2 model. Refine scale, stance, root motion, and foot targets with joint-limited inverse kinematics. Check whether [GVHMR's static-joint correction](https://github.com/zju3dv/GVHMR/blob/main/hmr4d/model/gvhmr/utils/postprocess.py) makes a foot appear fixed to the ground while the board rolls underneath it.
   - During setup and landing, favor low slip relative to the moving deck where each foot is supported.
   - During the pop and leveling, allow the rear foot to release and the front foot to slide. For the tre flip, allow the scoop and flick to overlap.
   - Remove contact constraints for each foot while it is clear of the board. Restore them independently as each foot catches. Downweight uncertain intervals.
5. **Check and export.** Restore real elapsed time before resampling to 50 Hz. Save the root trajectory, named joint angles and velocities, event times, confidence masks, source metadata, and any corrections. Convert into the pinned trainer's format and check the loaded sequence. Preview the source overlay and the G1 side by side at quarter speed. Check phase order, foot clearance, joint limits, speed spikes, and deck intersections. Compare timing at the original frame rate around the pop.

**Optional checks after the first pass.** Keep the baseline if it works. If foot angles or release and catch timing look wrong, run [ViTPose++ WholeBody](https://github.com/ViTAE-Transformer/ViTPose#wholebody-dataset) on the same clip. Use confident 2D heel and toe landmarks to refine the projected foot positions. Compare both overlays at the pop and catch and keep the extra step only if it improves alignment without adding jitter. Try [RT-DETR](https://github.com/lyuwenyu/RT-DETR) only if [GVHMR's default detector](https://github.com/zju3dv/GVHMR/blob/main/hmr4d/utils/preproc/tracker.py) repeatedly loses or crops the rider.

**Reference acceptance.** Keep the first clip only if the setup, pop, flight, and landing are recognizable after retargeting. If tracking fails, try a cleaner clip, another view, or mask the unreliable interval. Avoid inventing unseen poses. A preview verifies timing and geometry only. MuJoCo attempts supply the actions and physical outcomes for learning. A pose sequence alone cannot show which motor commands will land the trick.

**Unmodified smoke test.** On a scheduled Adroit GPU, use an isolated checkout of [BlinkMimic](https://github.com/fuyichen0725/blinkmimic). Record the revision, driver, GPU, memory, and resolved package versions. Review dataset terms before downloading anything. Inspect the current README and run its environment sanity test before one short training run. The upstream commands below are signposts from the reviewed release. They have not been run here and belong in the upstream checkout.

```bash
uv sync
tools/download_data.sh
uv run python tools/test_env.py
bash scripts/train.sh logs/run_s0 --seed 0
```

These commands include a dataset download and a GPU run. Use them only when working on M3. The upstream README advises disabling asynchronous evaluation probes with `--eprobe_async 0` on a shared GPU. Confirm how the pinned launcher forwards options. A normal tracking run checks the toolchain only. Skip the full multi-seed reproduction. Check asset and data terms before any redistribution. Use independently authored trick references for this project.

**Skateboard adaptation.** BlinkMimic learns to predict the next state from MuJoCo transitions. It improves a policy through predicted sequences and adds learned corrections to a reference. An inaccurate contact prediction can make an impossible action look good. Test the smallest viable adaptation before investing in optimized training.

| Upstream area | Minimum work for our pilot |
| --- | --- |
| [Scene and resets](https://github.com/fuyichen0725/blinkmimic/blob/main/src/blinkmimic/env.py) | Add the independent board. Restore robot and board poses, velocities, truck and wheel state, phase, and observation history consistently. Check one-step replay. |
| [Dynamics](https://github.com/fuyichen0725/blinkmimic/blob/main/src/blinkmimic/networks.py) | Carry board state through the buffer and learned model. Predict board linear and angular motion and update orientation consistently. Verify the action affects the board through contact. |
| [Rewards and termination](https://github.com/fuyichen0725/blinkmimic/blob/main/src/blinkmimic/mdp.py) | Replace floor-height and world-speed foot assumptions with deck-relative geometry and slip. Allow deliberate release, flick, and inversion. Use smooth training signals for imagined rollouts and discrete measurements for scoring. |
| [Training recipe](https://arxiv.org/html/2611.16422v1) | Replace long failure windows with phase-local practice suited to a short trick. Disable mirroring until it also transforms stance, board state, and rotation signs correctly. Optimize GPU graph capture after correctness. |

**Decision point.** Collect short MuJoCo sequences around weight shifts, tail strikes, and landing contact. Hold out entire attempts. From identical saved states and actions compare learned predictions with MuJoCo at 1, 4, and 8 control steps. Plot board height, pitch, spin, foot separation, and contact timing. Check that small changes in scoop direction or timing produce the right changes in predicted motion. Judge policies in MuJoCo, never by imagined return alone.

Continue with BlinkMimic if setup works and the model captures useful changes in contact and motion. If predicted pops repeatedly have the wrong direction, predicted catches miss in MuJoCo, or adapting the model consumes the pilot budget, switch to **motion-guided PPO** in [mjlab](https://github.com/mujocolab/mjlab/blob/main/docs/source/training/motion_imitation.rst). PPO learns from MuJoCo attempts directly. Reuse the same scene, observations, references, and scorer. No second complete training stack is needed in advance.

#### M3 reference results

Made 2026-12-29 from the owner's four clips. Scripts are in `src/clip/`, and the result is `assets/ollie.npz`. Rebuild it with `python -m src.reference`.

| Clip | Verdict |
| --- | --- |
| 5 | Used for the crouch and pop. Still camera, whole body and board visible, regular stance. Eases in and out of 8x slow motion |
| 3 | Used, mirrored, for the flight, catch, landing and ride away. Still camera, goofy stance, steady 3.6x slow motion. Starts right at the pop |
| 4 and 6 | Not used. The camera moves, railings hide the feet, and the ollies go onto or over obstacles |

**Real time.** Rolling speed is steady, so distance travelled was used as the clock, and gravity on the skater's center of mass checked it. Two different skaters then agree on board tilt to about 2 degrees at 0.08, 0.12, 0.16 and 0.20 s after the pop.

**Feet and board.** GVHMR's body misses the ankles by 6 to 10 cm, and its back foot passed through the board in clip 5. The feet therefore come from a separate heel and toe tracker, and the board comes from tracking its two near wheels. Rolling height, which should be zero, reads within about 0.5 cm.

**On the G1.** The timing, foot path and body style are the skaters'. The jump is smaller: 18 cm of wheel height and 0.34 s in the air, against their 60 to 77 cm and 0.45 s. The hips follow gravity in the air, and the tail strikes at 36.7 degrees, which is where our board's tail really touches. Shoes stay within 4 mm of not cutting the deck.

**Changes from the plan.** GMR and CoTracker were not needed. A custom solver gave better control of the feet, and the wheels were clear enough to track directly. GVHMR ran on the Mac because Adroit's queue looked long. Its SMPL body files are non-commercial, and the clips are other people's footage.

**Limits.** The across-the-board foot position cannot be seen from the side, so the feet are assumed centered. The reference is a motion, not proof the robot can do it.

### M4 — Learn a convincing ollie

**Learn** how rewards, starting states, and feedback change a learned skill.

1. Train a specialist from the prepared stance. Reward useful posture, rising body motion, rear-foot pressure toward the tail, front-foot release, a timely tail strike, board clearance, leveling, catch, and stabilization. Keep physical outcomes more important than matching every reference frame. Penalize falls, excessive effort, and uncontrolled slip during support.
2. Practice short sections using physically consistent resets. Prefer saved simulator states for contact-heavy phases. Build up to full attempts, then widen the initial foot placement, speed, and heading. Include a variable wait before the cue and an extended balance phase afterward.
3. Log failures by phase. For a low board, inspect the pop and rear-foot clearance. For a high nose, inspect front-foot guidance and timing. For a clean catch followed by a fall, inspect landing position, compliance, and recovery.
4. Run full attempts from fresh starts and inspect successful and failed replays. As a first progress check, aim for 8 clean rides away in 10 fixed-setup trials with small, recorded variations. Repeating an identical deterministic start ten times adds little information.

**Exit check.** The owner can trigger a rolling ollie, see the physical contact sequence, reproduce a success from a checkpoint, and understand the common failures. Save this working policy before starting the tre flip.

#### M3 training and M4 results

Finished 2026-12-29. The robot lands a learned ollie on cue. Try it with `mjpython -m src.skate`.

**Final score.** One frozen policy, native MuJoCo 4.2, `src/events.py` unchanged since M2, no resets mid-trick. Every attempt rolls for a random 0 to 4 s before the cue.

| Starts | Landed and rode away | Also still riding 5 s later |
| --- | --- | --- |
| 100 normal (small changes in stance, speed and joints) | 100 / 100 | 100 / 100 |
| 100 disturbed (also a 20 to 40 N shove, sensor noise, and changed friction, trucks and motor gains) | 99 / 100 | 99 / 100 |

An earlier round with a slower cue scored 100 / 100 and 94 / 100 on other starts. Median clearance is 18 cm and median airtime 257 ms. The one failure was a foot that bounced at touchdown.

**What the policy knows.** Joint angles and speeds, gyro, gravity direction, its own last command, which way its own pelvis faces, and the reference clock. A test scrambles the board's position, speed and trucks, and the motor commands do not change at all. The heading input was added because the robot turned 20 to 90 degrees while popping.

**Audit.** 20 of 20 land at 3,200 Hz physics. No joint passes the real motors' speed limits, motors sit at full torque under 0.5% of the time, and no overlap exceeds 4 mm. The policy takes 0.3 ms to run and a full step takes 1.7 ms of the 20 ms available.

**How it was trained.** BlinkMimic's method with the skateboard added to its learned model (`src/train/`). An easy 10 cm ollie came first on the Mac, then the full one on part of an A100 on Adroit, in about 1.6 hours of slot time. The policy never trained in MuJoCo 4.2.

**Decision point.** Keep the learned model. PPO was written as a fallback and is barely tested. On 26 unseen attempts, 8 steps ahead at the pop, the model is off by a median 4.6 mm in board height and 0.7 degrees in tilt. It predicts 99% of tail strikes, within 3 ms on average. It is weak at predicting how small leg changes move the board (correlation 0.15 for height, 0.35 for tilt).

**Problems found on the way.** The compiled reward gave NaN gradients on the GPU only, so it stays uncompiled. An early policy fell just after the scorer's one-second window, so training now includes 3 s of riding away and the table above also counts who is still up at 5 s.

**Limits.** One ollie per run, because the feet land further forward than they start. It only rides at about 1 to 1.4 m/s on flat ground. Starting errors twice the trained size were not retested on the final policy. An earlier policy landed 25 of 40 there. Nothing here has touched a real robot.

**The shaking, and its fix.** The owner ran the first policy and saw it shake. The whole body oscillated at about 5.5 Hz while riding, even with no sensor noise or shove. The rhythm came from the policy, not the physics: locking the trucks, doubling friction or changing motor damping left its frequency within 0.3 Hz. It cost only about 0.3% of the reward, so nothing discouraged it. Changing motor commands while riding now costs 40x more (`--smooth 2`), and the same as before around the pop. That alone made the front foot bounce for 30 to 40 ms after landing, so a foot that should be planted now costs reward when it lifts.

| Same starts, no resets | First policy | Calm policy |
| --- | --- | --- |
| Normal starts landed | 200 / 200 | 197 / 200 |
| Disturbed starts landed | 195 / 200 | 193 / 200 |
| Joint speed while waiting, normal starts | 0.6 rad/s | 0.02 rad/s |

The calm policy was chosen from seven on 200 separate practice starts. Every miss is a missed catch. It also lands 20 of 20 at 3,200 Hz physics and stays within the motors' speed limits.

**Known flaws of the calm policy.** Training longer made landings worse in all three calm runs that started well, so it comes from about 7 minutes into its run (iteration 2874) and stopping at the right time still matters. The planted-foot cost did not cure this. The left hand hits the left thigh for about 35 ms around landing and overlaps it by up to 17 mm. The first policy touched it too, by up to 3.5 mm.

### M5 — Learn a tre flip

**Learn** coupled rotation, exploration during brief contact, and the limits of feedback during flight.

- Reuse the M3 extraction pipeline on full-body tre flip footage. Check scoop, flick, release, catch, and landing timing against [Mitchie Brusco's tutorial](https://www.youtube.com/watch?v=QpZfDnZPNTM) and [Skateology slow motion](https://www.youtube.com/watch?v=QuOcEBS8Qfk). The scoop and flick may overlap. If board orientation is ambiguous, use only reliable timing and body targets. Let the simulator measure both rotations. Try the complete trick directly.
- Reward progress toward **both** a backside 360° spin and one kickflip. Encourage the board to stay within reach, grip side up at catch, with the rider retaining the original stance and heading. Stop rewarding rotation once the target is reached. Penalize extra spins and wrong-direction flips in evaluation.
- If rotation stalls, isolate the failure. Check a shove-it for missing scoop, a kickflip for missing roll, or a pre-catch reset for poor landing. Train a separate intermediate skill only when it resolves a specific problem.
- Reject visual shortcuts. Distinguish the nose from the tail, view attempts from overhead and the side, and compare actual deck motion with measured rotations. A full turn returns to the initial orientation, so a final pose cannot prove the trick happened.

**Exit check.** Show repeated complete tre flips from a rolling start with no mid-trick reset. Save both successful and failed seeds. Report rotation, catch, and ride-away rates separately before claiming robustness.

#### M5 reference results

Local extraction on 2026-12-29, uncommitted, no training. See [clip commands](src/clip/README.md#tre-flip) and the [G1 rebuild command](README.md#run-it). The two CJ recordings contain the jumps just before the MOV playback start. Remuxing the original video streams recovered both. CJ2 supplies the crouch, arm swing, ankle paths and roll-away. CJ1 starts during extension. The third view has 706 distinct pictures of the feet and deck, with much of the upper body outside the frame. Each is a separate attempt.

Both CJ clips show the front foot catching first, about 0.375 s from the estimated tail strike. The back foot is still off the board as the front foot steadies it. In CJ2, the rear foot and wheels come down around 0.458 s. Timing is approximate to a 24 Hz picture. Ankle separation in the image grows to 2.76 times the setup spacing in CJ2 and 2.85 times in CJ1. The arms swing up as the legs separate, then come down asymmetrically. A single camera cannot establish the exact scoop depth, ankle roll or force.

The regular-stance G1 preview uses CJ2's estimated 0.74 m leg length for scaling, 1.2 m/s travel and a proposed 0.38 s flight. The front catch marker is about 0.31 s after pop. The robot widens the arm swing where its hands would hit its legs.

**Rear ankle correction.** The old target kept the sole aligned to the rising deck too long. At the planned pop it pointed 2.3° up. Pivoting on the forefoot during extension gives 15.4° down, close to CJ2's estimated 15.1°. The assumed scoop moves the toe about 44 mm heelward over the last 100 ms. The filter fits rear shoe contact within 2 mm on the saved samples. The largest supported shoe overlap across both feet is 2.31 mm. Peak joint speed is 12.2 rad/s. The center of mass stays within 1.5 cm of the centerline and no self-contact was found at 50 Hz or between poses at 400 Hz. Review `runs/m5/ankle/rear-ankle.mp4`, `runs/m5/review.mp4` and `runs/m5/slow/feet.mp4`.

**Scoop diagnostic.** Run `.venv/bin/python -m src.tre_scoop` locally. Deterministic rolling start 160 ms before the planned pop. Both runs leave the board to physics. At 1600 and 3200 Hz, untrained position targets with velocity compensation missed the tail strike. Imposing the rider pose and velocity each tick produced a strike about 28–29 ms late, with signed yaw of −85° and −103° and roll of −322° and −313° respectively at the planned front catch. These angles are sensitive to contact timing. Neither test demonstrates a tre flip. No training or scoring ran for M5.

**Motion search, in progress.** The body reference alone cannot do the trick, so a search over motor targets is looking for a scoop that works in MuJoCo and survives small random changes. One planned motion now passes the tre flip scorer and is waiting for the owner's review. The owner must approve a video of the motion before any tre flip training starts, and the motion must end with both feet on the board and the rider still up. Method, results and world-model tests are in [TRAINING_LOG.md](TRAINING_LOG.md#tre-flip-before-any-training). `src/events.py` can now score a tre flip, and `src/train` accepts a reference whose board turns over.

### M6 — Make both tricks interactive and robust

**Learn** closed-loop control, real-time performance, and recovery under changed conditions.

- Build a small local viewer. Suggested controls are a trick selector, space to cue, reset, pause, single step, slow-motion replay, and a repeatable disturbance key. Display phase, speed, contact flags, and the latest outcome. Start riding on the board. A user may select specialist policies while balanced.
- Keep physics and 50 Hz inference independent of rendering. Log missed deadlines and wall-clock speed. Check the same checkpoint in native MuJoCo and the GPU setup. Compare distributions and short traces, since long contact sequences can diverge.
- Change one variable at a time, then combine modest variations in rolling speed, stance, friction, and brief pushes. Keep held-out starts separate from training. Pair runs from the same initial state with and without a disturbance. Inspect whether the policy changes its actions and still lands.
- If failures cluster near a recoverable phase, save states shortly before it and mix retries with complete attempts. Include controller history and phase. Preserve fresh full runs for scoring. A safe step-off can be shown separately but always counts as a missed trick.

**Exit check.** A user can select, trigger, reset, and replay both learned skills at real-time speed and inspect how the rider responded to disturbances. Document hardware, checkpoint, control latency, test ranges, and actual success rates. Leave a clean setup path, a demo command, an evaluation command, and a short walkthrough of one success and one failure. Verify from a clean checkout using the documented asset and checkpoint locations.

### M8 — Stairs

Requested by the owner on 2026-12-30: the same policy also does both tricks down one, two and three stairs.

Each number of stairs has its own target motion, made from the flat one by [src/stair_clips.py](src/stair_clips.py): roll in faster, fall as gravity says, absorb, stand up. All sets of stairs sit side by side in one world. Training starts from the best flatground policy and holds it to its old behaviour on flat ground. Whoever gives the cue watches the board and times the pop to the edge. The policy cannot sense where that is.

**Done on 2026-12-30.** Results, the problems on the way and what still isn't right are in the [training log](TRAINING_LOG.md#stairs). To watch it: `.venv/bin/mjpython -m src.skate --policy runs/m6/final/policy.npz`, then T to change trick and Space to cue.

**Next, if it is worth more.** Finish teaching it not to stomp the board down in the air (runs 47 to 50 and 52, small steps, several more hours). Disturbed tre flips down one stair are the weakest group at 73 of 100, and 11 of the 27 misses never touch the tail down.

### M7 — Share it

Requested by the owner on 2026-12-30, for after the policy, the official tests and the crowd video are done.

- **A video to post.** The owner's inspiration is `reference post video.mov` in their Downloads folder. Borrow ideas, not its structure, shots or words. Skateboarding is harder than the snowboarding it shows, because the board leaves the feet, and several strong clips already exist in `runs/`.
- **A website where the policy runs live in the browser,** with a visual account of how the project got there. The inspiration is <https://brian-muen.github.io/snowboard-mimic/>. It must be visually interesting and must not copy that site.
- **Before anything goes online,** get the owner's approval and check the rights to the April board graphic, the skate footage and anything made from it.

## Independent evaluation

Write the scorer alongside the environment. It reads simulator state and contact events independently of the policy's reward. Count **every** full, cued attempt in the denominator. Distinguish preparation failure, weak pop, wrong rotation, board escape, missed catch, and post-landing fall.

| Check | Proposed scoring rule |
| --- | --- |
| Legitimate takeoff | Tail contacts the ground during the pop. Board and rider leave the ground through physical contact. Log airtime and peak minimum board clearance. Exclude contact chatter and tiny bounces. |
| Ollie | Board rises, levels out, and stays under the rider. Reject a rider-only jump, unintended spin, or flip. |
| Tre flip | Measure the signed path from scoop through catch. Require one full backside spin and one full kickflip with overlapping rotation during the same airborne maneuver. Reject extra turns and rotation completed by sliding on the ground. |
| Catch | Verify feet return to the grip side, with the first catch by touchdown and both feet supported during landing. Count a two-foot catch separately from a stable rollout. |
| Ride away | Wheels return to the ground, both feet stay aboard, no other body part touches the board or the ground, and the rider remains balanced and rolls forward for 2.5 seconds. Lapses under 50 ms are forgiven. |

**Rotation checks.** Record orientation at physics rate. Track the nose heading and roll of the deck around its changing long axis continuously. Test unwrapping, coupled motion, and near-vertical nose directions before trusting the labels. Flag ambiguous cases for review. Simply subtracting endpoint angles, summing absolute spin, or adding independent world-axis rotations can miscount the trick. Validate on known orientation sequences for an ollie, pure kickflip, shove-it, correct tre, reversed flip, partial turn, and overrotation. Include a false-positive case that spins forward and then reverses.

**Reporting.** Start with short smoke tests. When policies stabilize, evaluate each skill on 100 recorded nominal starts and 100 unseen disturbed starts if affordable. Freeze tolerances and perturbation ranges before the final run. Show successes / attempts, a representative replay, failures, and actual measured performance. Earlier discussion suggested 80% nominal and 50% disturbed as aspirational targets. The owner has left the final targets open. Report the denominator even if the sample is small.

## Compute and project hygiene

| Resource | Intended use |
| --- | --- |
| Local CPU | Scene editing, reference preview, deterministic physics checks, scoring, and playback |
| Princeton Adroit | Scheduled GPU smoke tests, short pilots, and checkpointed training when available. Check the assigned GPU and VRAM before choosing batch size. [Cluster documentation](https://researchcomputing.princeton.edu/adroit) |
| Prime Intellect | Paid fallback for uninterrupted training after a pilot establishes throughput. Confirm current balance and hourly rate. Budget by measured wall time, including setup and evaluation. |

For a first paid pilot propose a **US$20 maximum** from the reported US$180 balance. This is a proposed ceiling, not a price prediction or approval. Use an explicit run time limit, take resumable checkpoints, and stop the instance when finished. Review cost per useful attempt and observed failure modes before spending more. No multi-GPU requirement or automatic parameter sweep.

Keep a small Python project as features arrive. A reasonable layout is `assets/` for original models and references, `src/` for simulation, control, training, and scoring, `tests/` for the physics and scorer checks, and ignored `runs/` for local outputs. Add each when used. Preserve upstream attribution and check licenses before distributing assets. Track enough metadata to replay a result, including model and reference revisions, seed, timestep, policy checkpoint, and initial conditions.

For selected attempts, store timestamps, joint state, commanded targets, board pose and velocity, contact points and forces, trick phase, and outcome. Use named joints, explicit units and frames, and a small versioned trace. Avoid logging full-rate data for every parallel environment. This supports debugging today and leaves room for future video comparison without implementing it now.

## Why this plan uses these ideas

| Source | What to carry forward | What remains uncertain |
| --- | --- | --- |
| [Waterloo and KIT study](https://arxiv.org/html/2612.13867v1) | MuJoCo Warp, independent skateboard, contact events, and phase rewards. Their simulated specialists landed 63/64 ollies and 62/64 kickflips after 550M and 441M training steps respectively. | Those runs do not predict our costs or demonstrate a tre flip. Skip generalist distillation and trick lines. |
| [The Blind Skateboarder project](https://aditya.bhatts.org/TheBlindSkateboarder/) and [original preprint](https://arxiv.org/html/2612.11084v1) | Hand-authored references, separate skills, preparation and stabilization, and progressively different starting stances. The original study trained in Isaac Lab and evaluated in MuJoCo. | Reuse the ideas in MuJoCo. No released skateboard training package or reference files were verified in the planning session. |
| [Expanded working manuscript, sections 2–3](https://aditya.bhatts.org/TheBlindSkateboarder/The-Blind-Skateboarder.pdf) | Distinguish completing a maneuver from staying upright. Hardware PPO trials recorded 10/12 ollies with balance retained and 11/12 shuvits with balance retained on seven. The kickflip demo ended in loss of balance. | The expanded simulation results used SuperMimic. Their failure-state practice trained a bail policy. Our optional retries aim to save the trick. Neither paper establishes tre flip feasibility. |
| [BlinkMimic paper](https://arxiv.org/abs/2611.16422) and [release](https://github.com/fuyichen0725/blinkmimic) | Preferred first experiment. Uses the desired MuJoCo stack, a learned dynamics model, a policy that corrects a reference, and practice directed at failures. | Its roughly 3.4-minute result on one RTX 4090 measured tracking 40 LAFAN1 clips. The published task does not establish performance on a moving deck. |
| [mjlab G1 motion example](https://github.com/mujocolab/g1_spinkick_example) and [HUSKY](https://github.com/TeleHuman/humanoid_skateboarding) | Useful implementation examples for G1 tracking and riding. | Neither is a ready-to-run tre flip. Check deck geometry, dependencies, and licensing before reuse. |

## Reach goals after the core demo

A future project could align a side-view phone clip to the simulated phases, compare visible motions, and test small changes in simulation. A humanoid's preferred action is not evidence of the right correction for a human. Personal coaching would require human validation. For now, preserve the replay data described above and spend no core development time or GPU budget on the video feature.
