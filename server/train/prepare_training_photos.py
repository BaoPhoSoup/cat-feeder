"""Turn the boxes from label_by_hand.py into training data for both models.

    python -m server.train.prepare_training_photos --held-back        # the normal way, see below
    python -m server.train.prepare_training_photos                    # newest labelled day = check set, the rest = training
    python -m server.train.prepare_training_photos --val 2026-12-27   # pick the check day yourself
    python -m server.train.prepare_training_photos --val 2026-12-26 --from 07:00   # check on that day from 7:00, train on everything before
    python -m server.train.prepare_training_photos --practice         # only one day so far: check on its last quarter (score looks too good)

Makes:
  cat_data/yolo_cat/     YOLO that finds cats: every box is just "cat"
  cat_data/yolo_names/   YOLO that finds AND names them: Belly / Miso (photos with a "not sure" box are left out)
  cat_data/yolo_who/     crops for the Belly vs Miso model (boxes with a name, at least 120 px)
  cat_data/yolo_sit/     crops for the sitting model (only boxes you checked for sitting, at least 120 px)
A whole day is kept for checking: photos seconds apart are near-twins, so mixing them makes the score look too good.
The normal way makes three groups by time, listed in cat_data/tests/held_back.txt (day, from, to, group):
  test = left out completely, only validate/validate_cat_detector.py uses them     validation = decides when training stops     the rest = training
Photos are shrunk to 640 px wide once and kept in cat_data/small/: training uses that size anyway, and it opens them 15x faster.
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

DATA = Path(os.environ.get("CAT_DATA", Path.home() / "Pictures" / "cat_data"))
MIN_SIDE = 120  # px, same as crop_cats.py
PAD = 0.1  # same as crop_cats.py

args = argparse.ArgumentParser()
args.add_argument("--val", help="day to keep for checking, e.g. 2026-12-27")
args.add_argument("--practice", action="store_true", help="split the newest day by time instead of keeping a whole day")
args.add_argument("--from", dest="start", help="check only from this time on the check day, e.g. 07:00 (the part before is training)")
args.add_argument("--held-back", action="store_true", help="three groups by time, from tests/held_back.txt")
args = args.parse_args()

labels = []
for f in sorted((DATA / "boxes").glob("*/*.json")):
    d = json.loads(f.read_text())
    if not d["skip"] and (DATA / d["photo"]).exists():
        labels.append((f.parent.name, f.stem, d))
days = sorted({day for day, _, _ in labels})
if len(days) < 2 and not ((args.practice or args.start) and days):
    raise SystemExit(f"Labelled days so far: {days or 'none'}. Need at least 2: one to train on, one to check with.")
val = args.val or days[-1]
if val not in days:
    raise SystemExit(f"No labelled photos on {val}. Labelled days: {', '.join(days)}")

GAP = 5  # minutes left out between training and checking in a practice run, so near-twins aren't on both sides
minute = lambda stem: int(stem[5:7]) * 60 + int(stem[7:9])  # 1225_213728 -> minutes since midnight
stems = [stem for day, stem, _ in labels if day == val]
cut = minute(stems[len(stems) * 3 // 4])
if args.start:
    cut = int(args.start[:2]) * 60 + int(args.start[3:5])
split_day = args.practice or args.start
held = []  # (day, from, to, "test" or "validation") in minutes
if args.held_back:
    for row in (DATA / "tests/held_back.txt").read_text().splitlines():
        day, a, b, group = row.split()[:4]
        held.append((day, *(int(t[:2]) * 60 + int(t[3:5]) for t in (a, b)), group))


def group_of(day, stem):
    """GAP: photos just before or after a held-back time are near-twins of it, so they are left out too."""
    if any(day == d and g == "test" and a - GAP <= minute(stem) < b + GAP for d, a, b, g in held):
        return "out"
    for d, a, b, g in held:
        if day == d and g == "validation" and a - GAP <= minute(stem) < b + GAP:
            return "val" if a <= minute(stem) < b else "out"
    return "train"


if held:
    labels = [l for l in labels if group_of(*l[:2]) != "out"]
elif split_day:
    labels = [l for l in labels if l[0] != val or not cut - GAP <= minute(l[1]) < cut]


def split_of(day, stem):
    if held:
        return group_of(day, stem)
    return "val" if day == val and (not split_day or minute(stem) >= cut) else "train"


def shrink(label):
    """The photo at 640 px wide, made the same way YOLO does it. Made once, then reused."""
    day, stem, d = label
    out = DATA / "small" / day / f"{stem}.jpg"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(DATA / d["photo"]))
        img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_LINEAR)
        part = out.with_suffix(".part.jpg")
        cv2.imwrite(str(part), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        part.rename(out)  # never a half-written photo


with ThreadPoolExecutor(4) as pool:
    list(pool.map(shrink, labels))


def build_dataset(name, classes):
    out = DATA / name
    shutil.rmtree(out, ignore_errors=True)
    count = {"train": [0, 0, 0], "val": [0, 0, 0]}  # photos, boxes, photos without a cat
    for day, stem, d in labels:
        if len(classes) > 1 and any(b["who"] not in classes for b in d["boxes"]):
            continue
        split = split_of(day, stem)
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        os.link(DATA / "small" / day / f"{stem}.jpg", out / "images" / split / f"{day}_{stem}.jpg")
        rows = [f"{classes.index(b['who']) if len(classes) > 1 else 0} {(b['x1'] + b['x2']) / 2:.6f} "
                f"{(b['y1'] + b['y2']) / 2:.6f} {b['x2'] - b['x1']:.6f} {b['y2'] - b['y1']:.6f}\n" for b in d["boxes"]]
        (out / "labels" / split / f"{day}_{stem}.txt").write_text("".join(rows))
        count[split][0] += 1
        count[split][1] += len(rows)
        count[split][2] += not rows
    out.mkdir(exist_ok=True)
    # no "path" line: YOLO then looks next to this file, so the folder also works on a Mac
    (out / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n" +
                                   "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
    for split, (n, boxes, empty) in count.items():
        print(f"{name:10s} {split:5s}: {n} photos, {boxes} boxes, {empty} without a cat")


build_dataset("yolo_cat", ["cat"])
build_dataset("yolo_names", ["belly", "miso"])

for name in ("yolo_who", "yolo_sit"):
    shutil.rmtree(DATA / name, ignore_errors=True)
count = {"yolo_who": {}, "yolo_sit": {}}
for day, stem, d in labels:
    img = None
    for i, b in enumerate(d["boxes"]):
        kinds = [("yolo_who", f"cat_{b['who']}")] if b["who"] != "cat" else []
        if "sit" in b:
            kinds.append(("yolo_sit", "sitting" if b["sit"] else "not_sitting"))
        if not kinds:
            continue
        if img is None:
            img = cv2.imread(str(DATA / d["photo"]))
        h, w = img.shape[:2]
        x1, y1, x2, y2 = int(b["x1"] * w), int(b["y1"] * h), int(b["x2"] * w), int(b["y2"] * h)
        if min(x2 - x1, y2 - y1) < MIN_SIDE:
            continue
        px, py = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
        for name, what in kinds:
            folder = DATA / name / split_of(day, stem) / what
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{day}_{stem}_{i}.jpg"), img[max(y1 - py, 0):y2 + py, max(x1 - px, 0):x2 + px])
            key = f"{folder.parent.name}/{what}"
            count[name][key] = count[name].get(key, 0) + 1
for name, c in count.items():
    print(f"{name:10s}", ", ".join(f"{k}: {v}" for k, v in sorted(c.items())) or "nothing yet")
print("Groups: " + "; ".join(f"{g} {d} {a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for d, a, b, g in held) if held else f"PRACTICE: checking on {val} from {cut // 60}:{cut % 60:02d}, the same evening it trains on" if args.practice
      else f"Check: {val} from {args.start}" if args.start
      else f"Check day: {val}")
