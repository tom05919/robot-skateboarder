#!/bin/bash
#SBATCH --job-name=full
#SBATCH --partition=all
#SBATCH --cpus-per-task=6
#SBATCH --mem=7G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.log
# The full test of one policy: N normal and N disturbed attempts, each after a random wait.
# usage: sbatch full_test.slurm policy.pt "tre flip" [N] [FIRST]. The official test is N=100 and FIRST=400, which uses starts 400 to 599. Choose a policy on starts 0 to 199.
cd /scratch/network/$USER/skate/ollie; export OMP_NUM_THREADS=1; P=../evalenv/bin/python
z=runs/m5/export/$(echo $1 | cut -d/ -f3- | tr / _ | sed 's/.pt$/.npz/'); mkdir -p runs/m5/export
mine=${z%.npz}_$SLURM_JOB_ID.npz  # Several jobs may need the same file at once, so each writes its own and only the first is kept.
[ -e $z ] || { $P -m src.train.export $1 --starts 1000 --out $mine > /dev/null && { ln $mine $z 2>/dev/null; rm -f "$mine"; } && [ -e $z ]; } || exit 1
echo "$1, $2"; $P -m src.skate --policy $z --score ${3:-100} --first ${4:-200} --trick "$2"; echo done
