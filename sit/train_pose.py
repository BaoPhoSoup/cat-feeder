"""Trains the small model that says what a cat is doing: sitting, lying down or moving. Graphics card, about 10 minutes. Qwen pauses while it runs.

It learns from every day except 28 December, and is tested on 28 December. Cats within 30 minutes of a test cat are left out,
they could be the same pose. Crouching cats (your label) are not in the training, only looked at after it: there are too few.
Versions 1 and 2 were tested in 5 random parts: code/train_pose_v2.py

    ~/venv/bin/python train_pose.py     # writes cat_data/sit/runs/pose_v3/ and cat_data/sit/pose_scores_v3.json. Set VERSION first
    Cats on /lying?doubt (doubt.json) are left out: they are being checked again.
"""
import collections
import datetime as dt
import json
import os

import shutil

import torch
from ultralytics import YOLO

import cat_folders as cf

torch.set_num_threads(2)
EPOCHS, NEAR = 30, 1800  # seconds
KINDS = {"yes": "sitting", "lying": "lying_down", "moving": "moving"}
VERSION = 3
OUT = cf.SIT / f"runs/pose_v{VERSION}"


def label(i, yours, claude):
    """Your answer first. Where you only said "not sitting", Claude's mark by eye. None = can't tell."""
    a = yours.get(i)
    return KINDS.get(claude.get(i) if a == "no" else a)


def train(name, cats, epochs=EPOCHS):
    data = OUT / "pictures"
    shutil.rmtree(data, ignore_errors=True)
    for c in cats:
        for g in ("train", "val"):  # YOLO wants a val folder. It gets the same pictures and decides nothing: the last round counts
            (data / g / c["kind"]).mkdir(parents=True, exist_ok=True)
        os.link(c["file"], data / "train" / c["kind"] / c["file"].name)
        if not any((data / "val" / c["kind"]).iterdir()):
            os.link(c["file"], data / "val" / c["kind"] / c["file"].name)
    m = YOLO("/home/cat/feeder/yolo11n-cls.pt")
    m.train(data=str(data), epochs=epochs, patience=0, imgsz=224, batch=32, device=0, workers=2, project=str(OUT), name=name,
            exist_ok=True, seed=0, plots=False, verbose=False, scale=.3, erasing=.2, hsv_v=.5)
    return YOLO(OUT / name / "weights/last.pt")


def look(m, c):
    p = m(str(c["file"]), imgsz=224, device=0, verbose=False)[0].probs.data.tolist()
    return {m.names[k]: round(v, 4) for k, v in enumerate(p)}


if __name__ == "__main__":
    yours, claude = cf.load("your_sitting.json"), cf.load("claude_pose.json")
    yours = {i: x["pose"] for i, x in cf.load("auto.json").items() if x["pose"] != "ask"} | yours  # labels by auto_labels.py. Yours win
    known, rest, again = [], [], cf.load("doubt.json")["pose"]
    for c in cf.cats():
        f = cf.SIT / "cut" / f"{c['id']}.jpg"
        if not f.exists() or c["id"] not in yours or c["id"] in again:
            continue
        c = {**c, "file": f, "kind": label(c["id"], yours, claude)}
        (known if c["kind"] else rest).append(c)
    when = {c["id"]: dt.datetime.fromisoformat(c["time"]) for c in known}
    test = [c for c in known if c["time"].startswith(cf.TEST_DAY)]
    days = [when[c["id"]] for c in test]
    other = [c for c in known if not c["time"].startswith(cf.TEST_DAY)]
    learn = [c for c in other if all(abs((when[c["id"]] - t).total_seconds()) > NEAR for t in days)]
    for name, cats in (("training", learn), ("test", test)):
        print(name, len(cats), dict(collections.Counter(c["kind"] for c in cats)), flush=True)
    print("left out, too close to the test:", len(other) - len(learn), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = [{c["id"]: g for g, cats in (("training", learn), ("test", test)) for c in cats}, {c["id"]: c["kind"] for c in learn + test}]
    saved = cf.SIT / f"label_versions/sitting_v{VERSION}.json"  # the exact labels of this version
    saved.unlink(missing_ok=True)
    saved.write_text(json.dumps(plan))
    m = train("all", learn)
    scores = {c["id"]: {"kind": c["kind"], "part": "test", "says": look(m, c)} for c in test}
    for c in rest:  # crouching, or no kind known
        scores[c["id"]] = {"kind": None, "you": yours[c["id"]], "says": look(m, c)}
    (cf.SIT / f"pose_scores_v{VERSION}.json").write_text(json.dumps(scores))
    n = collections.Counter((s["kind"], max(s["says"], key=s["says"].get)) for s in scores.values() if s["kind"])
    for k in KINDS.values():
        print(f"{k:11}", {j: n[k, j] for j in KINDS.values()}, flush=True)
    print("DONE", flush=True)
