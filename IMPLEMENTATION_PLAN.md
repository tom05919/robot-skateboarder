# Robot Skateboarder implementation plan

**Build a MuJoCo demo where the user cues an ollie or a tre flip on a rolling skateboard, the G1 reacts to the board every control tick, and the rider lands and rolls away.** Learn how each piece works well enough to explain, debug, and extend it.

[Handoff](#session-handoff) · [Decisions](#what-the-owner-decided) · [Control loop](#how-the-pieces-fit) · [Milestones](#milestones) · [Scoring](#independent-evaluation) · [Compute](#compute-and-project-hygiene) · [Sources](#why-this-plan-uses-these-ideas) · [Reach goals](#reach-goals-after-the-core-demo)

## Session handoff

| Item | Current state |
| --- | --- |
| Snapshot | Planning complete. Repository contains documentation only. No simulator, assets, environments, policies, or checkpoints have been built or tested here. |
| Next task | **M1, board mechanics on CPU.** Get a free skateboard rolling and popping in a deterministic, inspectable MuJoCo scene before adding the humanoid. |
| First evidence to bring back | A repeatable headless check, a slow-motion side view or replay command, and a time series of tail contact, wheel contacts, deck pitch, and clearance. |
| Compute | No jobs submitted or credits spent by this setup. Princeton Adroit access and about US$180 of Prime Intellect credits were reported by the owner. Availability, rates, balance, and installed software remain unverified. |
| Open choices | Regular or goofy, exact board dimensions and mass distribution, final speed range, and first usable expert clip. Start regular, left foot forward, for initial diagrams if unspecified. Record the actual stance of each clip. |
| Blockers | None for CPU work. No working skateboard adaptation of BlinkMimic has been verified. |

**Suggested first prompt in a fresh session**

> Read AGENTS.md and IMPLEMENTATION_PLAN.md. Start M1 only. Show me what the physics model is doing and how to run and inspect the tests locally. Keep the first version small and explain any simplifications.

Update this table as work proceeds. For each completed experiment, leave the commit, runnable command, seed, relevant configuration, evidence location, and the next decision. Keep large artifacts outside Git.

## What the owner decided

- **Primary motivation.** Learn practical robotics through a project the owner cares about as a skateboarder. A working, understandable demo matters more than novelty, publishing, or running an algorithm tournament.
- **Core scope.** A full simulated humanoid, a physically independent skateboard, learned ollie and tre flip skills, and an interactive real-time demo that responds to changes while rolling. One policy per trick is fine. A single network is optional.
- **Constraints.** MuJoCo only. No physical humanoid is available. The owner prefers trying BlinkMimic first. Keep compute modest and avoid long queues or paid sweeps until a small run shows progress.
- **Useful intermediate skills.** A kickflip or shove-it can isolate a failure. Either can be skipped if the tre flip progresses directly. Mounting, pushing, steering, switch tricks, trick lines, and autonomous navigation can wait. Start on the board at a supplied forward speed.
- **Training references.** Automatically extract poses from expert footage and adapt them to the robot. The owner need not perform or film either trick. Skip building a keyframe editor. Keep manual work to review and small corrections.
- **Reach goals only.** A product for personal video uploads, individual technique analysis, and coaching. Offline extraction of our own training references is part of the core project.

This project is independent of the earlier camera augmentation work. That work varied the appearance of objects the robot often could not interact with. Here the board's motion actually changes what the robot must do. The useful idea carried forward is targeted practice on recoverable mistakes. VLA training, generative imagery, and self-distillation add no required dependency.

**Planning convention.** Milestones, thresholds, timing values, file names, and spending limits below are proposals. Record changes and their reasons. No performance or cost figures are measurements from this repository yet.

## How the pieces fit

```text
User cue + reference phase + recent robot measurements
                      |
                      v
             learned controller  <----- optional board observations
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
- Start with joint positions and velocities, gravity direction, torso angular velocity, previous actions, a short history, and a trick command or reference phase. Give the critic and learned dynamics access to board and contact state. The **actor may also see board state** in our simulation-only pilot. Record exactly what it sees. Restrict it to onboard signals later only if useful.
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

### M2 — Put the G1 on the board

**Learn** inverse kinematics, PD control, actuator limits, and the difference between a target and an achieved motion.

- Load a documented [G1 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1). Verify joint names, order, foot collision shapes, torque limits, and compatibility with the chosen training model. Record asset sources and licenses.
- Start in a balanced crouch. Set board and rider to compatible forward velocities at reset and initialize wheel spin consistently. Check for initial foot penetration, slipping, and impulsive launches. A second reset should reproduce the first.
- Inspect joint errors and contacts during a standing hold and slow roll. If a fixed pose is unstable, use a short stabilization reference or simple balance controller before learning a trick. Keep disturbances disabled until the nominal setup works.
- Add a small event monitor for setup, crouch, tail strike, flight, catch, touchdown, and stabilization. Use measured contact transitions with debouncing. Leave room for the scoop and flick to overlap.

**Exit check.** Demonstrate a short balanced hold and a slow rolling start with bounded joint targets and no artificial supports. Save a repeatable initialization for training. Check that an ordinary jump with the board left behind fails the trick scorer.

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

### M4 — Learn a convincing ollie

**Learn** how rewards, starting states, and feedback change a learned skill.

1. Train a specialist from the prepared stance. Reward useful posture, rising body motion, rear-foot pressure toward the tail, front-foot release, a timely tail strike, board clearance, leveling, catch, and stabilization. Keep physical outcomes more important than matching every reference frame. Penalize falls, excessive effort, and uncontrolled slip during support.
2. Practice short sections using physically consistent resets. Prefer saved simulator states for contact-heavy phases. Build up to full attempts, then widen the initial foot placement, speed, and heading. Include a variable wait before the cue and an extended balance phase afterward.
3. Log failures by phase. For a low board, inspect the pop and rear-foot clearance. For a high nose, inspect front-foot guidance and timing. For a clean catch followed by a fall, inspect landing position, compliance, and recovery.
4. Run full attempts from fresh starts and inspect successful and failed replays. As a first progress check, aim for 8 clean rides away in 10 fixed-setup trials with small, recorded variations. Repeating an identical deterministic start ten times adds little information.

**Exit check.** The owner can trigger a rolling ollie, see the physical contact sequence, reproduce a success from a checkpoint, and understand the common failures. Save this working policy before starting the tre flip.

### M5 — Learn a tre flip

**Learn** coupled rotation, exploration during brief contact, and the limits of feedback during flight.

- Reuse the M3 extraction pipeline on full-body tre flip footage. Check scoop, flick, release, catch, and landing timing against [Mitchie Brusco's tutorial](https://www.youtube.com/watch?v=QpZfDnZPNTM) and [Skateology slow motion](https://www.youtube.com/watch?v=QuOcEBS8Qfk). The scoop and flick may overlap. If board orientation is ambiguous, use only reliable timing and body targets. Let the simulator measure both rotations. Try the complete trick directly.
- Reward progress toward **both** a backside 360° spin and one kickflip. Encourage the board to stay within reach, grip side up at catch, with the rider retaining the original stance and heading. Stop rewarding rotation once the target is reached. Penalize extra spins and wrong-direction flips in evaluation.
- If rotation stalls, isolate the failure. Check a shove-it for missing scoop, a kickflip for missing roll, or a pre-catch reset for poor landing. Train a separate intermediate skill only when it resolves a specific problem.
- Reject visual shortcuts. Distinguish the nose from the tail, view attempts from overhead and the side, and compare actual deck motion with measured rotations. A full turn returns to the initial orientation, so a final pose cannot prove the trick happened.

**Exit check.** Show repeated complete tre flips from a rolling start with no mid-trick reset. Save both successful and failed seeds. Report rotation, catch, and ride-away rates separately before claiming robustness.

### M6 — Make both tricks interactive and robust

**Learn** closed-loop control, real-time performance, and recovery under changed conditions.

- Build a small local viewer. Suggested controls are a trick selector, space to cue, reset, pause, single step, slow-motion replay, and a repeatable disturbance key. Display phase, speed, contact flags, and the latest outcome. Start riding on the board. A user may select specialist policies while balanced.
- Keep physics and 50 Hz inference independent of rendering. Log missed deadlines and wall-clock speed. Check the same checkpoint in native MuJoCo and the GPU setup. Compare distributions and short traces, since long contact sequences can diverge.
- Change one variable at a time, then combine modest variations in rolling speed, stance, friction, and brief pushes. Keep held-out starts separate from training. Pair runs from the same initial state with and without a disturbance. Inspect whether the policy changes its actions and still lands.
- If failures cluster near a recoverable phase, save states shortly before it and mix retries with complete attempts. Include controller history and phase. Preserve fresh full runs for scoring. A safe step-off can be shown separately but always counts as a missed trick.

**Exit check.** A user can select, trigger, reset, and replay both learned skills at real-time speed and inspect how the rider responded to disturbances. Document hardware, checkpoint, control latency, test ranges, and actual success rates. Leave a clean setup path, a demo command, an evaluation command, and a short walkthrough of one success and one failure. Verify from a clean checkout using the documented asset and checkpoint locations.

## Independent evaluation

Write the scorer alongside the environment. It reads simulator state and contact events independently of the policy's reward. Count **every** full, cued attempt in the denominator. Distinguish preparation failure, weak pop, wrong rotation, board escape, missed catch, and post-landing fall.

| Check | Proposed scoring rule |
| --- | --- |
| Legitimate takeoff | Tail contacts the ground during the pop. Board and rider leave the ground through physical contact. Log airtime and peak minimum board clearance. Exclude contact chatter and tiny bounces. |
| Ollie | Board rises, levels out, and stays under the rider. Reject a rider-only jump, unintended spin, or flip. |
| Tre flip | Measure the signed path from scoop through catch. Require one full backside spin and one full kickflip with overlapping rotation during the same airborne maneuver. Reject extra turns and rotation completed by sliding on the ground. |
| Catch | Verify feet return to the grip side, with the first catch by touchdown and both feet supported during landing. Count a two-foot catch separately from a stable rollout. |
| Ride away | Wheels return to the ground, both feet stay aboard, no body part hits the ground, and the rider remains balanced and rolls forward for at least one second. |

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
