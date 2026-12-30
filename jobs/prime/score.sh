#!/bin/bash
# Inside the sandbox: score each new save of a run on every trick, without filming, until the training process is gone.
# usage: score.sh RUN ATTEMPTS WORKERS
cd /root/skate; r=$1; mkdir -p runs/progress; touch runs/progress/checkpoints.jsonl; export OMP_NUM_THREADS=1
[ -e TRAINING_LOG.md ] || echo "<!-- Written by src.train.record. Do not edit below. -->" > TRAINING_LOG.md
while true; do
  new=0; busy=$(grep -lazE "^src.train$" /proc/[0-9]*/cmdline 2>/dev/null | wc -l)  # The slim image has no pgrep.
 
  for p in $(ls -t runs/m6/$r/policy_0*.pt 2>/dev/null | head -1); do  # Newest first. Older ones are skipped if it falls behind.
    i=$((10#$(basename $p .pt | cut -d_ -f2)))
    grep -q "\"run\": \"$r .*\"iteration\": $i," runs/progress/checkpoints.jsonl && continue
    new=1; evalenv/bin/python -m src.train.record $p --run $r --attempts $2 --workers $3 --no-clips 2>/dev/null
  done
  [ $busy = 0 ] && [ $new = 0 ] && break
  [ $new = 0 ] && sleep 10
done; echo "scoring finished"
