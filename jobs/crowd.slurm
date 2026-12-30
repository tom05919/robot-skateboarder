#!/bin/bash
#SBATCH --job-name=crowd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:59:00
#SBATCH --output=%x-%j.log
# Draw the crowd on a whole A100. The small training slices cannot render. usage: sbatch crowd.slurm still|render crowd.npz out
cd /scratch/network/$USER/skate/ollie; export MUJOCO_GL=egl PYTHONUNBUFFERED=1
time ../evalenv/bin/python experiments/crowd/crowd.py $1 $2 $3; echo done
