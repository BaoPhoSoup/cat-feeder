#!/bin/bash
# Frees space on the Pi: deletes its own copy of a photo once it is KEEP_MINUTES old AND the server has the same file.
# "Same" = the contents match (checksum), not just the name. Anything missing or different on the server is kept.
# Only touches photos/<day>/<folder>/*.jpg on the Pi. Never changes anything on the server. Run every 5 minutes by cron.
#   clean_photos.sh --check    only say what would be deleted
export LC_ALL=C
. "$(dirname "$(readlink -f "$0")")/../../server.env" || exit 1   # SERVER=user@address, not in Git
KEEP_MINUTES=5
DATA="${CAT_DATA:-$HOME/Pictures/cat_data}"
LOG="${CLEAN_LOG:-$HOME/cat_sync/clean_log.txt}"
exec 9>"$HOME/cat_sync/clean_lock"
flock -n 9 || exit 0   # the last run is still busy
cd "$DATA" || exit 1
t=$(mktemp -d) || exit 1
trap 'rm -r "$t"' EXIT
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

/usr/bin/find photos -type f -name '*.jpg' -mmin +$KEEP_MINUTES -print0 > "$t/old"
[ -s "$t/old" ] || exit 0
# -n: compare only, nothing is sent. -c: compare the contents. -ii: also list the files that match.
if ! nice -n 19 ionice -c3 rsync -a -n -c -ii --from0 --files-from="$t/old" --timeout=600 --out-format='%i|%n' \
    -e "ssh -i $HOME/.ssh/cat_server -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10" \
    ./ "$SERVER": > "$t/compare" 2> "$t/errors"; then
  say "could not compare with the server, nothing deleted: $(tail -1 "$t/errors")"
  exit 1
fi
# ".f" = a file whose contents are the same on the server
sed -nE 's#^\.f[^|]*\|(photos/[0-9-]+/[a-z_]+/[0-9_]+\.jpg)$#\1#p' "$t/compare" > "$t/same"
old=$(tr -cd '\0' < "$t/old" | wc -c)
same=$(wc -l < "$t/same")
if [ "$1" = --check ]; then
  echo "$old photos are over $KEEP_MINUTES minutes old, $same are the same on the server and would be deleted, $((old - same)) kept"
  exit 0
fi
tr '\n' '\0' < "$t/same" | xargs -0 -r rm -f --
say "deleted $same photos the server also has, kept $((old - same)) it doesn't, $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ') free"
