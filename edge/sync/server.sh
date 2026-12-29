#!/bin/bash
# How many photos are labelled on the server, how many questions are left, and the last photos sent.
. "$(dirname "$(readlink -f "$0")")/../../server.env" || exit 1   # SERVER=user@address, not in Git
page="http://${SERVER#*@}:8002"
curl -sf -m 20 "$page/list" | python3 -c '
import json, sys
try: l = json.load(sys.stdin)
except ValueError: sys.exit("The page is not up: the server is still doing its first scan, or it is off.")
print(sum(p["done"] for p in l), "photos labelled,", sum(not p["done"] for p in l), "questions left")'
echo "$page"
[ -f ~/cat_sync/log.txt ] && tail -3 ~/cat_sync/log.txt
