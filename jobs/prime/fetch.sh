#!/bin/bash
# Copy the runs and their scores back from the sandbox named in runs/m6/prime_id. usage: fetch.sh [watch]
# Only the newest run is copied. Everything on the sandbox is lost when it ends, so keep this running while it trains.
cd "$(dirname "$0")/../.."; export PRIME_DISABLE_VERSION_CHECK=1; t=$(mktemp -d); trap 'rm -f "$t"/back.tgz "$t"/why; rmdir "$t"' EXIT
# tar answers 1 when a log grew while it was being read, which is fine.
while true; do
  ID=$(cat runs/m6/prime_id)
  rm -f "$t/back.tgz"  # The download asks before it overwrites.
  if prime sandbox run $ID --plain -- bash -c "cd /root/skate; mkdir -p runs/progress; touch runs/progress/checkpoints.jsonl; cp runs/progress/checkpoints.jsonl runs/m6/prime_scores.jsonl; tar czf /root/back.tgz runs/m6/prime_scores.jsonl \$(ls -dt runs/m6/*/log.txt | head -1 | xargs dirname); [ \$? -le 1 ]" > "$t/why" 2>&1 \
     && prime sandbox download $ID /root/back.tgz "$t/back.tgz" --plain > "$t/why" 2>&1 && tar xzf "$t/back.tgz"; then
    echo "$(date '+%H:%M') copied, $(wc -l < runs/m6/prime_scores.jsonl | tr -d ' ') scores"; bad=0
  else
    bad=$((bad + 1)); echo "$(date '+%H:%M') could not copy: $(tail -c 300 "$t/why" | tr '\n' ' ')"; [ $bad -ge 12 ] && exit 1
  fi
  [ "$1" = watch ] || break
  sleep 150
done
