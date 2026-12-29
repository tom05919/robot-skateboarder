# From skate clips to a G1 reference

These scripts turned two slow-motion clips into `assets/human_ollie.npz`. `src/reference.py` then turns that into `assets/ollie.npz` for the robot. Clips, weights and intermediate files live in `runs/m3`, which Git ignores.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `features.py` | Finds the skater, 17 joints, heels and toes in every distinct picture |
| 2 | `clock.py` | Recovers real time from slow motion using steady rolling speed, checked against gravity |
| 3 | `wheels.py`, `wheels_fix.py` | Tracks the two near wheels, which gives the board's position and tilt |
| 4 | `motion.py` | Runs GVHMR at normal speed on staggered frames to get the 3D body |
| 5 | `measure.py` | Puts the board and feet in metres, in the deck's own frame |
| 6 | `compose.py` | Joins clip 5 (crouch, pop) and mirrored clip 3 (flight, landing) |
| Check | `overlay.py`, `compare.py` | Body over the clip, and both skaters beside the G1 |

They need GVHMR, its weights, and the SMPL and SMPL-X neutral bodies in `runs/m3/GVHMR`, plus the separate Python 3.10 environment in `runs/m3/venv`. The SMPL files need a free account. Clip-specific frame numbers and hand-read wheel marks are in the scripts and in the plan's M3 results.

## Tre flip

Run from the repository root on the original Mac with the M3 environment, weights, cached RTMW model, FFmpeg and the three original MOV files. The visible CJ clips start after the jumps. Preserve the originals and recover the encoded frames before the QuickTime edit point into silent copies. These windows and frame numbers apply only to these recordings.

```bash
mkdir -p runs/m5/{cj1,cj2,slow}
for i in 1 2; do
    ffmpeg -v error -ignore_editlist 1 -i "$HOME/Downloads/CJ_tre_flip$i.mov" -an -c:v copy -avoid_negative_ts disabled -movflags +faststart "runs/m5/cj$i/source.mov"
done
ffmpeg -v error -ignore_editlist 1 -i "$HOME/Downloads/tre_flip_slomo.mov" -an -c:v copy -avoid_negative_ts disabled -movflags +faststart runs/m5/slow/source.mov

runs/m3/venv/bin/python src/clip/features.py "$PWD/runs/m5/cj2/source.mov" 0 2.20 "$PWD/runs/m5/cj2/pose.npz"
runs/m3/venv/bin/python src/clip/features.py "$PWD/runs/m5/cj1/source.mov" 0 1.35 "$PWD/runs/m5/cj1/pose.npz"
runs/m3/venv/bin/python src/clip/tre_motion.py cj2
runs/m3/venv/bin/python src/clip/tre_motion.py cj1
runs/m3/venv/bin/python src/clip/tre_slow.py
runs/m3/venv/bin/python src/clip/tre.py
.venv/bin/python -m src.tre_reference
.venv/bin/python -m unittest tests.test_tre_reference
.venv/bin/python -m src.clip.tre_review
```

- **CJ2** is the primary regular-stance take. CJ1 is an independent check. Both move right with the left foot leading. The 60 Hz recordings show about 24 distinct pictures per second. Repeated pictures near the edit show changes to the player interface. The movement filter in `tre_motion.py` removes those duplicates. The 33 and 54 retained pictures feed four staggered GVHMR passes. Resampling adds no new observations.
- **Feet** use ViTPose and RTMW ankles plus RTMW heels and both toe landmarks. The two ankle estimates differ by a median 2.7 and 2.5 pixels on the respective 900 × 652 images. Raw GVHMR ankle projections differ from their midpoint by 12.0 and 12.8 pixels. Those differences measure agreement between estimators. There is no ground truth. Masked toe positions at the pop are interpolated. Shoe direction uses an assumed 24 cm heel-to-toe distance and toes facing the camera. The model supplies depth. The transverse scoop and shoe roll remain uncertain.
- **Upper body** uses GVHMR pelvis and chest rotations with confidence-weighted image corrections to shoulders, elbows and wrists. The source tracks remain in `runs/m5/cj1/human.npz` and `runs/m5/cj2/human.npz`. The G1 solver preserves the arm swing through the catch and widens it near self-contact.
- **Slow motion** uses the visible knees and shoes only. Its 706 pictures are in the recovered first 23.5 seconds. `runs/m5/slow/feet.npz` stores pixel tracks, masks, model scores and screen times. The slow take has its own timing, so the comparison aligns it by visible events. Look around 5 s for the scoop and 17–20 s for the catch in `runs/m5/slow/feet.mp4`. Gold marks ankles, mint marks heels and toes.
- **Outputs** are `assets/human_tre.npz` (CJ2, hip-relative joints in metres, shoe directions, rotations, image observations and event times relative to pop) and `assets/tre.npz` (50 Hz G1 joint and root targets, separate catch markers). World X follows travel, Z points up. `support_pose` is estimated rolling and tail-strike geometry, with NaNs wherever `support_valid` is false. The preview omits the deck in flight. Neither file measures contact forces or establishes a successful simulated trick.
