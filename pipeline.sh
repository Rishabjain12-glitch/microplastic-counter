#!/bin/bash
set -u

cd "$(dirname "$0")" || exit 1

DL_DIR="$HOME/mnt/Downloads"
SAMPLES_DIR="$DL_DIR/New Compressed (zipped) Folder 2"
OUT_DIR="marked pictures/New Compressed (zipped) Folder 2"

export MP_ONLY="30.13,30.14,30.15,30.16,30.17,30.18,40.13,40.14,40.15,40.16,40.17,40.18,50.14,50.15,50.16,50.17,50.18,60.13,60.14,60.15,60.16,60.18,70.13,70.15,70.16,70.17,70.18,v.13,v.14,v.15,v.16,v.17,v.18"

mkdir -p .extracted
echo "pipeline started: $(date)"

while true; do
  for archive in "$DL_DIR"/MP_*.tar; do
    [ -e "$archive" ] || continue
    sample=$(basename "$archive" .tar)
    sample=${sample#MP_}
    [ -e ".extracted/$sample" ] && continue

    sz1=$(stat -c %s "$archive" 2>/dev/null || stat -f %z "$archive")
    sleep 3
    sz2=$(stat -c %s "$archive" 2>/dev/null || stat -f %z "$archive")
    [ "$sz1" = "$sz2" ] || continue

    tar -tf "$archive" >/dev/null 2>&1 || continue
    if tar -xf "$archive" -C "$SAMPLES_DIR"; then
      touch ".extracted/$sample"
      n_bmp=$(tar -tf "$archive" | grep -c '\.bmp$')
      echo "extracted $sample ($n_bmp bmp files)"
    fi
  done

  python3 -u counting.py work "$SAMPLES_DIR" 2>&1 | grep -v -i warn
  rc=${PIPESTATUS[0]}
  if [ "$rc" = "3" ]; then
    tar_count=$(ls "$DL_DIR"/MP_*.tar 2>/dev/null | wc -l | tr -d ' ')
    ext_count=$(ls .extracted 2>/dev/null | wc -l | tr -d ' ')
    if [ -e downloads_finished ] && [ "$tar_count" = "$ext_count" ]; then
      break
    fi
    sleep 20
  fi
done

python3 -u counting.py collect "$SAMPLES_DIR" 2>&1 | grep -v -i warn
python3 make_workbook.py "$OUT_DIR/counts.csv" "$OUT_DIR/particles.csv" "$OUT_DIR/Microplastic results - new samples.xlsx"
echo "pipeline finished: $(date)"
