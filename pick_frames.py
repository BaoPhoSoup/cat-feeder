"""Keeps the best frame of every second around a moving cat and deletes the others.

The Pi sends 3 frames a second to cat_data/burst/<day>/MMDD_HHMMSS_0.jpg, _1 and _2. The best one moves to
cat_data/photos/<day>/cat/ (or no_cat/) as MMDD_HHMMSS.jpg, so the labeling works as if the Pi had sent only that one.
Best = the most cats, then: how sure our detector is, the whole cat in the picture, and how clear the cat is.
One frame is always kept, also when no cat was found: those are the seconds the detector still has to learn.
server_label.py runs this all the time.
"""
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2

DATA = Path(os.environ.get("CAT_DATA", "/data/cat_data"))
MODEL = Path(__file__).parent / "yolo_cats_v4_1.pt"  # our newest detector. auto_label.py and follow_cat.py use it too
PER_SECOND = 3  # frames the Pi saves per second (detect_test.py)
LATE = 180  # seconds: don't wait longer than this for a missing frame
EDGE = 6  # px: a box this close to the border is a cat that is cut off
model = None


def look(img, boxes):
    """[(sureness, whole cat in the picture, clearness)] for each cat box, at most the 2 surest."""
    h, w = img.shape[:2]
    out = []
    for (x1, y1, x2, y2), conf in sorted(boxes, key=lambda b: -b[1])[:2]:
        crop = cv2.cvtColor(img[int(y1):int(y2) + 1, int(x1):int(x2) + 1], cv2.COLOR_BGR2GRAY)
        whole = x1 > EDGE and y1 > EDGE and x2 < w - EDGE and y2 < h - EDGE
        out.append((conf, whole, cv2.Laplacian(crop, cv2.CV_32F).var()))
    return out


def best(looks):
    """Which frame to keep. looks: what look() said about each frame. No cat anywhere: the middle one."""
    if not any(looks):
        return len(looks) // 2
    clearest = max(c for cats in looks for _, _, c in cats) or 1

    def value(n):
        cats = looks[n]
        return len(cats), sum(conf + 0.3 * whole + 0.3 * clear / clearest for conf, whole, clear in cats)
    return max(range(len(looks)), key=value)


def pick(second, files):
    """Keep one of these frames of the same second. Returns how many were deleted."""
    global model
    day = files[0].parent.name
    if any((DATA / "photos" / day / d / f"{second}.jpg").exists() for d in ("cat", "no_cat")):
        for f in files:  # this second was already saved as a quiet frame
            f.unlink()
        return len(files)
    good = [(f, img) for f, img in ((f, cv2.imread(str(f))) for f in files) if img is not None]
    if not good:
        bad = DATA / "burst_unreadable" / day
        bad.mkdir(parents=True, exist_ok=True)
        for f in files:
            f.rename(bad / f.name)
        return 0
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(MODEL))
    results = model([img for _, img in good], imgsz=640, conf=0.4, verbose=False)
    looks = [look(img, list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))) for (_, img), r in zip(good, results)]
    n = best(looks)
    folder = DATA / "photos" / day / ("cat" if looks[n] else "no_cat")
    folder.mkdir(parents=True, exist_ok=True)
    good[n][0].rename(folder / f"{second}.jpg")  # first the best one is safe, then the others go
    for f in files:
        f.unlink(missing_ok=True)
    return len(files) - 1


def run(limit=40):
    """Handles up to `limit` seconds. Returns how many it did."""
    seconds = defaultdict(list)
    for f in sorted((DATA / "burst").glob("20*/*_[0-9].jpg")):
        seconds[f.parent.name, f.stem[:-2]].append(f)
    done = gone = 0
    started = time.time()
    for (_, second), files in sorted(seconds.items()):
        if len(files) < PER_SECOND and time.time() - max(f.stat().st_mtime for f in files) < LATE:
            continue  # the rest may still be on its way
        gone += pick(second, files)
        done += 1
        if done >= limit:
            break
    if done:
        print(f"kept the best frame of {done} seconds, deleted {gone} others, {(time.time() - started) / done:.1f} s each", flush=True)
    return done


if __name__ == "__main__":
    while run():
        pass
