#!/bin/bash
# Copy policies, scores and clips back from Adroit, then rewrite the table in TRAINING_LOG.md. All scoring happens there.
# usage: fetch.sh        once
#        fetch.sh watch  every two minutes, until no job of mine is left
cd "$(dirname "$0")/.."; H=${ADROIT:?Set ADROIT to user@adroit.princeton.edu}; O="ssh -o ControlPath=$HOME/.ssh/adroit.sock -o BatchMode=yes"; R=/scratch/network/${H%%@*}/skate
while true; do
  left=$($O $H 'squeue -h -u $USER | wc -l') || { sleep 60; $O $H true || { echo "lost contact with Adroit"; exit 1; }; continue; }
  rsync -a --exclude last.pt -e "$O" $H:$R/ollie/runs/m5/ runs/m5/
  for r in $($O $H "ls $R/scores"); do
    rsync -a --exclude checkpoints.jsonl -e "$O" $H:$R/scores/$r/runs/progress/ runs/progress/
    mkdir -p runs/progress/parts; rsync -a -e "$O" $H:$R/scores/$r/runs/progress/checkpoints.jsonl runs/progress/parts/$r.jsonl
  done
  .venv/bin/python - <<'P'
import glob, json
from src.train.table import STORE, table
have = set(open(STORE / "checkpoints.jsonl"))
new = list(dict.fromkeys(l for p in sorted(glob.glob(str(STORE / "parts/*.jsonl"))) for l in open(p) if l.endswith("\n") and l not in have))
if new:
    open(STORE / "checkpoints.jsonl", "a").writelines(new)
    table()
for r in map(json.loads, new):
    print(f"{r['run']} {r['iteration']} ({r['minutes']} min): landed {r['landed']}/{r['attempts']}, still up {r['still_up']}", flush=True)
P
  [ "$1" = watch ] || exit 0
  [ "$left" = 0 ] && { echo "all jobs finished"; exit 0; }
  sleep 120
done
