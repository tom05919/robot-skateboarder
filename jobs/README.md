# Running on Adroit

Training, scoring, filming and the full tests run on Princeton's Adroit cluster. The Mac edits, commits and fetches results.

Everything is under `/scratch/network/$USER/skate`: `ollie/` is a copy of this repository, `blinkmimic/.venv` trains, and `evalenv` scores in MuJoCo 4.2. Sign in first, because only the owner can type the password and approve Duo:

```bash
ssh -M -S ~/.ssh/adroit.sock -o ControlPersist=12h -o ServerAliveInterval=60 -fN user@adroit.princeton.edu
```

| Script | What it does |
| --- | --- |
| [train.slurm](train.slurm) | Trains one policy on both tricks on part of a GPU, starting from another run |
| [stairs.slurm](stairs.slurm) | Trains one policy on both tricks on flat ground and down 1, 2 and 3 stairs |
| [score.slurm](score.slurm) | Scores and films every new save of one run on six processor cores, until training ends |
| [full_test.slurm](full_test.slurm) | The full test of one policy on one trick, normal and disturbed |
| [full_test_all.sh](full_test_all.sh) | Submits the full test for both tricks on flat ground and every set of stairs, side by side |
| [crowd_simulate.slurm](crowd_simulate.slurm), [crowd.slurm](crowd.slurm) | The video of hundreds of robots: simulate them on processors, then draw them on a whole A100 |
| [tests.slurm](tests.slurm) | Runs every test, each part in the environment it needs |
| [fetch.sh](fetch.sh) | Copies policies, scores and clips to the Mac and updates TRAINING_LOG.md. Set `ADROIT` first |

Copy changed code over with `rsync -a src tests assets "$ADROIT:/scratch/network/user/skate/ollie/"` before submitting. Small jobs start sooner, so ask for little memory and time.

To build the scoring environment again: `uv venv --python 3.12 evalenv`, then install `mujoco==4.2.0 numpy==2.2.3 imageio-ffmpeg==0.6.0 pillow==11.3.0 torch==2.9.0+cpu`.

## Renting a GPU from Prime Intellect

Only with a spending cap from the owner. A sandbox deletes itself, disk included, when its time is up, and there is no separate storage to forget about. Prices on 2026-12-30: spot H100 $2.15, RTX Pro 6000 $1.52 and A100 $1.25 an hour, plus about $0.73 for 16 processor cores, 32 GB of memory and 40 GB of disk. A spot machine can be taken back with five minutes' notice.

```bash
prime sandbox create python:3.11-slim --gpu-count 1 --gpu-type H100_80GB --spot --cpu-cores 16 --memory-gb 32 --disk-size-gb 40 --timeout-minutes 300 --network-allow pypi.org --network-allow files.pythonhosted.org --network-allow download.pytorch.org --network-allow download-r2.pytorch.org --yes
```

1. Write the sandbox's id to `runs/m6/prime_id`. Pack `src tests assets jobs/prime` and the target motions with `tar`, upload them, and unpack them in `/root/skate`. The board's graphic is a PNG in `assets`, and the model does not build without it.
2. Run [prime/setup.sh](prime/setup.sh), which takes under a minute, then [prime/train.sh](prime/train.sh) and [prime/score.sh](prime/score.sh) in the background with `nohup setsid`.
3. Keep [prime/fetch.sh](prime/fetch.sh) `watch` running on the Mac. Everything on the sandbox is lost when it ends.
4. `prime sandbox delete ID --yes`, then check that `prime sandbox list` is empty.

**Check how fast a machine starts GPU calls before training on it.** This trainer makes tens of thousands of small ones per step. One call took 8 millionths of a second on Adroit, 29 on the H100 sandbox and 73 on the RTX Pro 6000 sandbox, where the GPU sat mostly idle. Large batches suit a rented H100 best. The slim image also has no C compiler, without which PyTorch quietly runs several times slower. `setup.sh` installs one.
