#!/bin/bash
#SBATCH --job-name=score
#SBATCH --partition=all
#SBATCH --cpus-per-task=6
#SBATCH --mem=7G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
# usage: sbatch score.slurm RUN [ATTEMPTS]. Scores and films each new save of one training run, until training is over.
r=$1; n=${2:-20}; top=/scratch/network/$USER/skate; here=$top/scores/$r  # Its own folder, so jobs never write to one file.
mkdir -p $here/runs/progress && cd $here && ln -sfn $top/ollie/src src && ln -sfn $top/ollie/assets assets && ln -sfn $top/ollie/runs/m5 runs/m5
cp $top/ollie/TRAINING_LOG.md . && [ -e runs/progress/checkpoints.jsonl ] || cp $top/ollie/runs/progress/checkpoints.jsonl runs/progress/
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
while true; do
  left=$(squeue -h -n tre -u $USER | wc -l) || { sleep 60; continue; }
  new=0
  for p in runs/m5/$r/policy_0*.pt; do
    [ -e "$p" ] || continue
    i=$((10#$(basename $p .pt | cut -d_ -f2)))
    grep -E "\"run\": \"$r( [a-z ]+)?\", \"iteration\": $i, \"rule\": 2," runs/progress/checkpoints.jsonl | grep -q "tre flip" && continue
    new=1; $top/evalenv/bin/python -m src.train.record $p --run $r --attempts $n --workers 6 2>/dev/null
  done
  [ $left = 0 ] && [ $new = 0 ] && { echo "all saves scored"; exit 0; }
  [ $new = 0 ] && sleep 30
done
