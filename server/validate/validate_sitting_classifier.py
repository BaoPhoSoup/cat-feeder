"""Tests the sitting model on 28 December, a day it never saw. Run it right after train/train_sitting_classifier.py.

It tests with the labels that were saved for this version, so a test never changes afterwards. Cats without a clear label,
like crouching ones, are only looked at: they don't count.

    ~/venv/bin/python -m server.validate.validate_sitting_classifier     # tests the VERSION in train/train_sitting_classifier.py, writes cat_data/sit/pose_scores_v3.json
"""
import collections
import json

import torch
from ultralytics import YOLO

from server.data_curation.label_sitting import label_queue as cf
from server.train.train_sitting_classifier import KINDS, OUT, VERSION, pose_label

torch.set_num_threads(2)


def classify_pose(m, i):
    p = m(str(cf.SIT / "cut" / f"{i}.jpg"), imgsz=224, device=0, verbose=False)[0].probs.data.tolist()
    return {m.names[k]: round(v, 4) for k, v in enumerate(p)}


if __name__ == "__main__":
    m = YOLO(OUT / "all/weights/last.pt")
    group, kind = json.loads((cf.SIT / f"label_versions/sitting_v{VERSION}.json").read_text())
    scores = {i: {"kind": kind[i], "part": "test", "says": classify_pose(m, i)} for i, g in group.items() if g == "test"}
    yours, claude, again = cf.load("your_sitting.json"), cf.load("claude_pose.json"), cf.load("doubt.json")["pose"]
    for c in cf.cats():
        i = c["id"]
        if i in yours and i not in kind and i not in again and not pose_label(i, yours, claude) and (cf.SIT / "cut" / f"{i}.jpg").exists():
            scores[i] = {"kind": None, "you": yours[i], "says": classify_pose(m, i)}
    (cf.SIT / f"pose_scores_v{VERSION}.json").write_text(json.dumps(scores))
    n = collections.Counter((s["kind"], max(s["says"], key=s["says"].get)) for s in scores.values() if s["kind"])
    for k in KINDS.values():
        print(f"{k:11}", {j: n[k, j] for j in KINDS.values()}, flush=True)
    print("right:", sum(n[k, k] for k in KINDS.values()), "of", sum(n.values()), flush=True)
