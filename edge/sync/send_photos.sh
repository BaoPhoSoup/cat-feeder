#!/bin/bash
# Sends new photos and clips to the server (/data/cat_data there). Run every minute by cron (crontab -e).
# If the server is off, the next run catches up. photos/ and test_clips/ are never deleted here (clean_photos.sh does that).
# burst/ (3 frames a second around a moving cat) goes first, and rsync removes each frame here once the server has it:
# the server keeps the best one of every second and deletes the others (pick_frames.py), so they can't be compared later.
export LC_ALL=C
. "$(dirname "$(readlink -f "$0")")/../../server.env" || exit 1   # SERVER=user@address, not in Git
exec 9>"$HOME/cat_sync/lock"
flock -n 9 || exit 0   # the last run is still busy
cd "$HOME/Pictures/cat_data" || exit 1
if [ -d burst ]; then
  find burst -type f -name '*.jpg' -mmin +0.2 -print0 | sort -z |
    nice -n 19 ionice -c3 rsync -a --remove-source-files --from0 --files-from=- --timeout=60 --out-format='%n' \
      -e "ssh -i $HOME/.ssh/cat_server -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10" \
      ./ "$SERVER": > "$HOME/cat_sync/last_burst.txt" 2>&1
  code=$?
  sent=$(grep -cE '\.jpg$' "$HOME/cat_sync/last_burst.txt")
  if [ $code -ne 0 ] || [ "$sent" -gt 0 ]; then
    echo "$(date '+%F %T') sent $sent burst frames, exit $code" >> "$HOME/cat_sync/log.txt"
  fi
fi
# files older than ~12 seconds only, so a half-written photo is never sent
mkdir -p runs
find photos test_clips runs -type f -mmin +0.2 -print0 |
  nice -n 19 ionice -c3 rsync -a --from0 --files-from=- --timeout=60 --out-format='%n' \
    -e "ssh -i $HOME/.ssh/cat_server -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10" \
    ./ "$SERVER": > "$HOME/cat_sync/last_run.txt" 2>&1
code=$?
sent=$(grep -cE '\.(jpg|mp4)$' "$HOME/cat_sync/last_run.txt")
if [ $code -ne 0 ] || [ "$sent" -gt 0 ]; then
  echo "$(date '+%F %T') sent $sent files, exit $code" >> "$HOME/cat_sync/log.txt"
fi
exit $code
