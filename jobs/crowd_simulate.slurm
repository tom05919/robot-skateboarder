#!/bin/bash
#SBATCH --job-name=crowdsim
#SBATCH --partition=all
#SBATCH --cpus-per-task=6
#SBATCH --mem=7G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log
# Simulate every robot of the crowd. usage: sbatch crowd_simulate.slurm policy.pt crowd.npz
cd /scratch/network/$USER/skate/ollie; export OMP_NUM_THREADS=1; P=../evalenv/bin/python
$P -m src.train.export $1 --starts 600 --out ${2%.npz}_policy.npz && $P experiments/crowd/crowd.py simulate ${2%.npz}_policy.npz $2; echo done
