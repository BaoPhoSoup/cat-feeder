#!/bin/bash
# Backs up the labels and trained models from the server to ~/cat_backup on the Pi. Run every hour by cron.
# One file per day, so a mistake today doesn't damage yesterday's copy. Photos are NOT in here: they are too big.
#   Put labels back:  ssh cat-server 'tar xzf - -C /data/cat_data' < ~/cat_backup/labels_2026-12-25.tar.gz
export LC_ALL=C
OUT="$HOME/cat_backup"
mkdir -p "$OUT/models" || exit 1
new="$OUT/.new.tar.gz"
say() { echo "$(date '+%F %T') $*" | tee -a "$OUT/log.txt"; }
if ssh -o BatchMode=yes -o ConnectTimeout=10 cat-server 'tar czf - -C /data/cat_data boxes' > "$new" 2>/dev/null &&
   n=$(tar tzf "$new" | grep -c '\.json$') && [ "$n" -gt 0 ]; then
  mv "$new" "$OUT/labels_$(date +%F).tar.gz"
else
  rm -f "$new"; say "FAILED: no labels copied"; exit 1
fi
rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=10" --include='yolo_cats*.pt' --exclude='*' \
  cat-server:/home/cat/cat-feeder/weights/ "$OUT/models/" 2>/dev/null || { say "FAILED: models not copied"; exit 1; }
say "$n labels, $(ls "$OUT/models" | wc -l) models saved"
