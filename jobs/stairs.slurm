#!/bin/bash
#SBATCH --job-name=tre
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Both tricks on flat ground and down 1, 2 and 3 stairs. usage: sbatch stairs.slurm NAME extra trainer arguments
cd /scratch/network/$USER/skate/ollie
export WARP_CACHE_PATH=/scratch/network/$USER/skate/warp-cache OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
n=$1; shift; s=runs/m6/ref
../blinkmimic/.venv/bin/python -m src.train --algo wm --ref runs/m3/ref/cue.npz,runs/m5/ref/tre_wait.npz,$s/ollie_1.npz,$s/ollie_2.npz,$s/ollie_3.npz,$s/tre_flip_1.npz,$s/tre_flip_2.npz,$s/tre_flip_3.npz \
  --out runs/m6/$n --pi-hidden 256,128 --smooth 2 --save-minutes 5 --max-minutes 115 "$@"
