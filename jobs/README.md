# Running on Adroit

Training, scoring, filming and the full tests run on Princeton's Adroit cluster. The Mac edits, commits and fetches results.

Everything is under `/scratch/network/$USER/skate`: `ollie/` is a copy of this repository, `blinkmimic/.venv` trains, and `evalenv` scores in MuJoCo 4.2. Sign in first, because only the owner can type the password and approve Duo:

```bash
ssh -M -S ~/.ssh/adroit.sock -o ControlPersist=12h -o ServerAliveInterval=60 -fN user@adroit.princeton.edu
```

| Script | What it does |
| --- | --- |
| [train.slurm](train.slurm) | Trains one policy on both tricks on part of a GPU, starting from another run |
| [score.slurm](score.slurm) | Scores and films every new save of one run on six processor cores, until training ends |
| [full_test.slurm](full_test.slurm) | The full test of one policy on one trick, normal and disturbed |
| [crowd_simulate.slurm](crowd_simulate.slurm), [crowd.slurm](crowd.slurm) | The video of hundreds of robots: simulate them on processors, then draw them on a whole A100 |
| [tests.slurm](tests.slurm) | Runs every test, each part in the environment it needs |
| [fetch.sh](fetch.sh) | Copies policies, scores and clips to the Mac and updates TRAINING_LOG.md. Set `ADROIT` first |

Copy changed code over with `rsync -a src tests assets "$ADROIT:/scratch/network/user/skate/ollie/"` before submitting. Small jobs start sooner, so ask for little memory and time.

To build the scoring environment again: `uv venv --python 3.12 evalenv`, then install `mujoco==4.2.0 numpy==2.2.3 imageio-ffmpeg==0.6.0 pillow==11.3.0 torch==2.9.0+cpu`.
