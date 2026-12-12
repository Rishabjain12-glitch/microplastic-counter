#!/bin/bash
# Usage:
#   bash round.sh unpack
#   bash round.sh count [seconds]

cd "$(dirname "$0")" || exit 1

DL_DIR="$HOME/mnt/Downloads"
SAMPLES_DIR="$DL_DIR/New Compressed (zipped) Folder 2"
RES_DIR="marked pictures/New Compressed (zipped) Folder 2/results"

export MP_ONLY="${MP_ONLY_SET:-30.13,30.14,30.15,30.16,30.17,30.18,40.13,40.14,40.15,40.16,40.17,40.18,50.14,50.15,50.16,50.17,50.18,60.13,60.14,60.15,60.16,60.18,70.13,70.15,70.16,70.17,70.18,v.13,v.14,v.15,v.16,v.17,v.18}"
mkdir -p .extracted

if [ "${1:-}" = "unpack" ]; then
  for archive in "$DL_DIR"/MP_*.tar; do
    [ -e "$archive" ] || continue
    sample=$(basename "$archive" .tar)
    sample=${sample#MP_}
    [ -e ".extracted/$sample" ] && continue

    sz1=$(stat -c %s "$archive" 2>/dev/null || stat -f %z "$archive")
    sleep 2
    sz2=$(stat -c %s "$archive" 2>/dev/null || stat -f %z "$archive")
    [ "$sz1" = "$sz2" ] || continue

    if tar -xf "$archive" -C "$SAMPLES_DIR"; then
      touch ".extracted/$sample"
      echo "extracted $sample"
    fi
    break
  done
  echo "extracted so far: $(ls .extracted | tr '\n' ' ')"
  exit 0
fi

export MP_SECONDS="${2:-25}"
export MP_BATCH=400
export PYTHONWARNINGS=ignore

for shard in 0 1 2 3; do
  MP_SHARD="${shard}/4" python3 counting.py work "$SAMPLES_DIR" > "/tmp/shard${shard}.txt" 2>&1 &
done
wait

echo "this round: $(cat /tmp/shard*.txt | grep -c ' | ')"
echo "total done: $(grep -l '"state": "done"' "$RES_DIR"/*.json 2>/dev/null | wc -l | tr -d ' ')"
grep -h -i -E "error|Traceback|SKIPPED" /tmp/shard*.txt | head -3
