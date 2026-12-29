"""Turns answers from the label pages into training folders, and lets new photos join the pages. sit_page.py runs this.

1. New cats: every cat box in cat_data/boxes, at least 150 pixels big, one per pose, at most one photo
   every 5 minutes, outside the test and validation times.
2. Folders: cat_data/sit/folders/<training or test>/<belly, miso or no_name>/<sitting, lying_down, crouching, moving or not_sorted>/
   28 December is the test, every other day is for training.
   Only cats that you answered are in there. Moving = on its feet, standing or walking. not_sorted = you said not sitting, but
   nobody has said yet if it's lying down or moving. Where Qwen and Claude agree on that, their answer counts until you give yours. They are rebuilt from the answers, so a changed answer moves the picture.
"""
import collections
import datetime as dt
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/data/cat_data")
SIT = DATA / "sit"
SMALLEST = 150  # pixels, longest side of the cat in a photo 2304 pixels wide
APART = 300  # seconds between two photos on the page, or a day would bring hundreds of cats to tap
TEST_DAY = "2026-12-28"  # no model learns from this day, from sitting model version 3 on
SAME = 0.75  # boxes overlapping this much within 30 minutes are the same pose
NEW = SIT / "new_cats.json"


def load(name):
    f = SIT / name
    return json.loads(f.read_text()) if f.exists() else {}


def cats():
    """Every cat on the pages. The order never changes, new cats join at the end."""
    order = {"test": 0, "validation": 1, "training": 2}  # the answer key first
    first = sorted(load("labels.json")["cats"], key=lambda c: (order[c["group"]], c["time"]))
    new = json.loads(NEW.read_text()) if NEW.exists() else []
    return [{"id": f"{c['group']}_{c['nr']}", **c} for c in first] + new


def held_back(day, clock):
    lines = [x.split() for x in (DATA / "tests/held_back.txt").read_text().splitlines() if x.strip() and x[0] != "#"]
    return any(day == h[0] and h[1] <= clock < h[2] for h in lines)


def overlap(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def add_new():
    """Cats in label files that aren't on the pages yet. Labels can come hours after the photo, so it always looks at all of them."""
    known = [(dt.datetime.fromisoformat(c["time"]), c["box"]) for c in cats() if c["group"] == "training"]
    new = json.loads(NEW.read_text()) if NEW.exists() else []
    had = len(new)
    for f in sorted((DATA / "boxes").glob("20*/*.json")):
        t = dt.datetime.strptime(f"{f.parent.name} {f.stem.split('_')[1]}", "%Y-%m-%d %H%M%S")
        if held_back(f.parent.name, t.strftime("%H:%M")):
            continue
        if any(0 < abs((t - u).total_seconds()) < APART for u, _ in known):
            continue
        label = json.loads(f.read_text())
        if label.get("skip") or not (DATA / label["photo"]).exists():
            continue
        near = [b for u, b in known if abs((t - u).total_seconds()) < 1800]
        for b in label["boxes"]:
            box = [b["x1"], b["y1"], b["x2"], b["y2"]]
            if max((box[2] - box[0]) * 2304, (box[3] - box[1]) * 1296) < SMALLEST or any(overlap(box, n) > SAME for n in near):
                continue
            near.append(box)
            known.append((t, box))
            new.append({"id": f"new_{f.stem}_{int(box[0] * 1000)}", "group": "training", "time": str(t), "photo": label["photo"], "box": box})
    if len(new) > had:
        tmp = NEW.with_suffix(".tmp")
        tmp.write_text(json.dumps(new))
        tmp.replace(NEW)
    return len(new) - had


def picture(c):
    """The photo of a cat. The label program sometimes moves photos between folders."""
    f = DATA / c["photo"]
    return cv2.imread(str(f if f.exists() else next(DATA.glob(f"photos/*/*/{f.name}"))))


def whole_cat(img, box, size=448):
    """A square picture around the whole cat, gray where it sticks out of the photo. The camera will have to cut the same way."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    r = 0.6 * max(x2 - x1, y2 - y1)
    left, top, side = int((x1 + x2) / 2 - r), int((y1 + y2) / 2 - r), int(2 * r)
    out = np.full((side, side, 3), 114, np.uint8)
    part = img[max(top, 0):top + side, max(left, 0):left + side]
    y, x = max(-top, 0), max(-left, 0)
    out[y:y + part.shape[0], x:x + part.shape[1]] = part
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def label_name(c):
    """The name in the label file, from the label page. Used when you haven't named this cat yet."""
    f = DATA / "boxes" / c["time"][:10] / f"{Path(c['photo']).stem}.json"
    boxes = json.loads(f.read_text())["boxes"] if f.exists() else []
    return next((b.get("who") for b in boxes if overlap([b["x1"], b["y1"], b["x2"], b["y2"]], c["box"]) > 0.9), None)


def pose(i, yours, qwen, claude, auto={}):
    """yes (sitting), lying, crouching, moving, no (not sitting, not sorted yet), unsure or None. Your answer always wins, then auto_labels.py."""
    a = yours.get(i) or auto.get(i, {}).get("pose")
    return qwen[i] if a == "no" and qwen.get(i) in ("lying", "moving") and qwen[i] == claude.get(i) else a


def build():
    """Folders from scratch. The pictures are cut once and then linked, so this is quick and takes no extra space."""
    names, cut = load("your_answers.json"), SIT / "cut"
    auto = load("auto.json")
    said = load("your_sitting.json"), load("qwen_pose.json"), load("claude_pose.json"), auto
    spread = collections.defaultdict(list)  # names that came along from another photo of the same stay (spread_names.py)
    for x in load("spread_names.json"):
        spread[Path(x["photo"]).stem].append((x["box"], x["who"]))
    cut.mkdir(exist_ok=True)
    fresh, count = SIT / "folders.new", collections.Counter()
    shutil.rmtree(fresh, ignore_errors=True)
    for c in cats():
        kind = {"yes": "sitting", "lying": "lying_down", "crouching": "crouching", "moving": "moving", "no": "not_sorted"}.get(pose(c["id"], *said))
        if not kind:  # not answered yet, or you can't tell
            continue
        who = names.get(c["id"])
        if who not in ("belly", "miso"):
            who = label_name(c)
        if who not in ("belly", "miso"):
            who = next((w for b, w in spread[Path(c["photo"]).stem] if overlap(b, c["box"]) >= 0.6), None)
        if who not in ("belly", "miso"):
            who = "no_name"
        f = cut / f"{c['id']}.jpg"
        if not f.exists():
            cv2.imwrite(str(f), whole_cat(picture(c), c["box"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        group = "test" if c["time"].startswith(TEST_DAY) else "training"
        to = fresh / group / who / kind
        to.mkdir(parents=True, exist_ok=True)
        os.link(f, to / f.name)
        count[group, who, kind] += 1
    if count:
        shutil.rmtree(SIT / "folders", ignore_errors=True)
        fresh.rename(SIT / "folders")
    return count


if __name__ == "__main__":
    print("new cats:", add_new())
    for k, n in sorted(build().items()):
        print(*k, n)
