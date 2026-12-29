"""How many moving cats does each version of the cat finder see? Runs on the 240 photos of the ball session of 28 December, with Claude's marks.

    nice ~/venv/bin/python -m server.validate.validate_cat_detector_moving 3 4     # versions, from weights/yolo_cats_v<nr>.pt. Another cutoff: CUT=.4 in front
"""
import collections
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # only opening the graphics card already pauses Qwen
import torch
from ultralytics import YOLO

torch.set_num_threads(2)
CUT = float(os.environ.get("CUT", ".5"))  # the cutoff on the camera
R = "/data/cat_data/"
P = json.load(open(R + "sit/blurry_photos.json"))
MARKS = [json.load(open(R + "sit/claude_blurry.json"))["photos"][p] for p in P]
TIME = [int(p.split("/")[-1][:-4]) for p in P]


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def hit(d, b):  # the marks are rough: overlapping, or the middle inside a slightly bigger box, counts
    w, h, x, y = (b[2] - b[0]) * .15, (b[3] - b[1]) * .15, (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    return iou(d, b) >= .2 or (b[0] - w <= x <= b[2] + w and b[1] - h <= y <= b[3] + h and iou(d, b) > .05)


def kind(i):
    """Moving = overlaps the cat of the photo 1/3 second before or after by less than 70%."""
    b, o = MARKS[i]["second_cat_box"], []
    for j in (i - 1, i + 1):
        if 0 <= j < len(P) and abs(TIME[j] - TIME[i]) < 450 and not MARKS[j]["unsure"]:
            n = MARKS[j]["second_cat_box"]
            o.append(iou(b, n) if n else 0)
    return "?" if not o else "moving" if min(o) < .7 else "still"


for v in sys.argv[1:]:
    m, c, seen = YOLO(f"weights/yolo_cats_v{v}.pt"), collections.Counter(), {}
    for i, p in enumerate(P):
        boxes = [d for d in m(R + p, imgsz=(384, 640), conf=.1, device="cpu", verbose=False)[0].boxes.data.tolist() if d[4] >= CUT]
        window = [d for d in boxes if d[2] < 440 and d[3] < 440]  # the other cat sat in the window the whole time
        rest, b = [d for d in boxes if d not in window], MARKS[i]["second_cat_box"]
        if b:
            seen[i] = any(hit(d, b) for d in rest)
            k = kind(i)
            c[k] += 1
            c[k, "found"] += seen[i]
            if k == "moving" and MARKS[i]["blurry"]:
                c["blurry"] += 1
                c["blurry", "found"] += seen[i]
        if not MARKS[i]["unsure"]:
            c["photos"] += 1
            c["window"] += bool(window)
            c["wrong"] += any(not (b and hit(d, b)) for d in rest)
    print(f"version {v}: moving {c['moving', 'found']} of {c['moving']} (blurry {c['blurry', 'found']} of {c['blurry']}), "
          f"still {c['still', 'found']} of {c['still']}, window cat {c['window']} of {c['photos']}, photos with a wrong box {c['wrong']}", flush=True)
