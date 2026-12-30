#!/bin/bash
#SBATCH --job-name=tre
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Train one policy on both tricks, continuing from a copy of PARENT. usage: sbatch train.slurm PARENT NAME extra trainer arguments
# TRE=path picks another tre flip to copy. Pass it with --export=ALL.
top=/scratch/network/$USER/skate; cd $top/ollie
export WARP_CACHE_PATH=$top/warp-cache OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
from=$1; n=$2; shift 2
mkdir -p runs/m5/$n && { [ -e runs/m5/$n/last.pt ] || cp runs/m5/$from/last.pt runs/m5/$n/; }
../blinkmimic/.venv/bin/python -m src.train --algo wm --ref runs/m3/ref/cue.npz,${TRE:-runs/m5/ref/tre_stand.npz} --out runs/m5/$n --pi-hidden 256,128 \
  --vary .25 --wm-first 150 --start-noise 1 --smooth 2 --save-minutes 5 --max-minutes 115 --resume "$@"
