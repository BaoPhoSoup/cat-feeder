"""One line per day about the training loop, in cat_data/loop_log.csv. run_data_curation.py refreshes it every hour.

    python -m server.grafana.report_daily_labels        # refresh it now and show it

frames = saved by the camera     moving cats = batches: runs of frames one second apart     in batches = frames in them
script / you / claude = who labelled     no cat = labelled frames without a cat     left out = skipped, not used
fixed = labels corrected afterwards     free GB = room left on the server (only known for today)
Scores of each model version are in cat_data/tests/scores.csv.
"""
import csv
import json
import os
import shutil
import time
from pathlib import Path

DATA = Path(os.environ.get("CAT_DATA", "/data/cat_data"))
LOG = DATA / "loop_log.csv"
COLUMNS = ["day", "frames", "GB", "moving cats", "in batches", "scanned", "script", "you", "claude", "no cat", "left out", "fixed", "free GB"]


def seconds(stem):
    return int(stem[5:7]) * 3600 + int(stem[7:9]) * 60 + int(stem[9:11])


def count_day(day):
    times, size = [], 0
    for folder in (DATA / "photos" / day).iterdir():
        for f in os.scandir(folder) if folder.is_dir() else []:
            if f.name.endswith(".jpg"):
                times.append(seconds(f.name[:-4]))
                size += f.stat().st_size
    times.sort()
    batches = inside = run = 0
    for n, t in enumerate(times):
        run += 1
        if n + 1 == len(times) or times[n + 1] - t > 2:
            if run >= 5:
                batches, inside = batches + 1, inside + run
            run = 0
    out = dict.fromkeys(COLUMNS, 0) | {"day": day, "frames": len(times), "GB": round(size / 1e9, 1), "moving cats": batches,
                                       "in batches": inside, "scanned": len(list((DATA / "auto" / day).glob("*.json")))}
    for f in (DATA / "boxes" / day).glob("*.json"):
        d = json.loads(f.read_text())
        out["left out" if d["skip"] else {"auto": "script", "claude": "claude"}.get(d.get("by"), "you")] += 1
        out["no cat"] += not d["skip"] and not d["boxes"]
        out["fixed"] += "fixed" in d
    return out


def write_csv():
    """Older days hardly change, but their labels can, so every day is counted again."""
    old = {r["day"]: r for r in csv.DictReader(LOG.open())} if LOG.exists() else {}
    today, rows = time.strftime("%Y-%m-%d"), []
    for folder in sorted((DATA / "photos").glob("20*")):
        r = count_day(folder.name)
        r["free GB"] = round(shutil.disk_usage(DATA).free / 1e9) if r["day"] == today else old.get(r["day"], {}).get("free GB", "")
        rows.append(r)
    tmp = LOG.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG)
    return rows


if __name__ == "__main__":
    rows = write_csv()
    for r in [dict(zip(COLUMNS, COLUMNS)), *rows]:
        print("  ".join(str(r[c]).rjust(max(len(c), 6)) for c in COLUMNS))
