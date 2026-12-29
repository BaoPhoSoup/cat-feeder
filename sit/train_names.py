"""Trains the small model that says who a cat is: Belly or Miso. Graphics card, a few minutes. Qwen pauses while it runs.

DINOv2 (a ready-made model from Meta) turns each cat into 384 numbers. We only learn which numbers mean Belly.
Names come from spread_names.py: a name you gave, on every photo where that cat stayed in the same spot. Running cats aren't in there.
At most 6 pictures per stay, or one long nap would count hundreds of times. Only cats that detector version 4 sees too:
the older labels took an empty tunnel for a cat 198 times.
Whole visits are split into 5 parts, and every cat is tested once by a model that never saw its visit. The last model learns from all.

    ~/venv/bin/python train_names.py     # writes cat_data/sit/name_model.pt and cat_data/sit/name_scores_v1.json
"""
import collections
import datetime as dt
import json
import random

import cv2
import torch
from ultralytics import YOLO

import cat_folders as cf
import spread_names as sn

VERSION = 1
PARTS, VISIT, STAY = 5, 1800, 6  # more than 30 minutes without a cat: a new visit
SMALLEST, SURE = 80, 0.5  # pixels, and the same cutoff as the camera
MEAN, STD = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)


def pick():
    stays = collections.defaultdict(list)
    for c in sorted(cf.load("spread_names.json"), key=lambda c: c["time"]):
        if sn.size(c) >= SMALLEST:
            stays[c["group"]].append(c)
    cats = [s[len(s) * k // n] for s in stays.values() for n in [min(len(s), STAY)] for k in range(n)]
    return sorted(cats, key=lambda c: c["time"])


def split(cats):
    """Visit -> part. Of 2000 random splits, the one that spreads Belly and Miso most evenly."""
    last, visit = None, -1
    for c in cats:
        t = dt.datetime.fromisoformat(c["time"])
        visit += last is None or (t - last).total_seconds() > VISIT
        c["visit"], last = visit, t
    total, n = collections.Counter(c["who"] for c in cats), collections.Counter((c["visit"], c["who"]) for c in cats)

    def uneven(parts):
        return max(abs(sum(n[v, w] for v, q in enumerate(parts) if q == p) / total[w] - 1 / PARTS) for p in range(PARTS) for w in total)
    r = random.Random(0)
    parts = min(([r.randrange(PARTS) for _ in range(visit + 1)] for _ in range(2000)), key=uneven)
    for c in cats:
        c["part"] = parts[c["visit"]]
    print(visit + 1, "visits", dict(total), flush=True)


def prepare(img):
    """More contrast, because the room is often dark."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2, (4, 4)).apply(lab[..., 0])
    return (torch.from_numpy(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)).permute(2, 0, 1) / 255 - MEAN) / STD


def look(cats):
    """Each cat -> its numbers, and the same for its mirror image. Cats that version 4 doesn't see are dropped."""
    detector = YOLO("/home/cat/feeder/yolo_cats_v4_1.pt")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().cuda()
    kept, numbers = [], []
    for c in cats:
        img = cf.picture(c)
        h, w = img.shape[:2]
        found = detector(img, imgsz=(384, 640), conf=SURE, device=0, verbose=False)[0].boxes.xyxy.tolist()
        if not any(cf.overlap([x1 / w, y1 / h, x2 / w, y2 / h], c["box"]) >= 0.4 for x1, y1, x2, y2 in found):
            continue
        cat = cf.whole_cat(img, c["box"], 224)
        with torch.no_grad():
            numbers.append(dino(torch.stack([prepare(cat), prepare(cat[:, ::-1])]).cuda()).float().cpu())
        kept.append(c)
    return kept, torch.stack(numbers)


def learn(x, belly, stay):
    """One layer. Belly and Miso count the same, and a long stay counts less per picture."""
    w = stay.clone()
    for k in (0, 1):
        w[belly == k] /= w[belly == k].sum()
    mean, std = x.mean((0, 1)), x.std((0, 1)) + 1e-6
    x = ((x - mean) / std).flatten(0, 1)
    belly, w = belly.repeat_interleave(2), w.repeat_interleave(2) / 4
    a, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    best = torch.optim.LBFGS([a, b], max_iter=200, line_search_fn="strong_wolfe")

    def step():
        best.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(x @ a + b, belly, reduction="none") * w).sum() + .03 * (a * a).sum()
        loss.backward()
        return loss
    best.step(step)
    return {"mean": mean, "std": std, "a": a.detach(), "b": b.detach()}


def says(m, x):
    """How sure it is that this is Belly, 0 to 1."""
    return torch.sigmoid((x - m["mean"]) / m["std"] @ m["a"] + m["b"])


if __name__ == "__main__":
    cats = pick()
    split(cats)
    everyone = len(cats)
    cats, x = look(cats)
    n = collections.Counter(c["group"] for c in cats)
    belly, stay = torch.tensor([float(c["who"] == "belly") for c in cats]), torch.tensor([n[c["group"]] ** -.5 for c in cats])
    part = torch.tensor([c["part"] for c in cats])
    for p in range(PARTS):
        m = learn(x[part != p], belly[part != p], stay[part != p])
        for i in (part == p).nonzero().flatten().tolist():
            cats[i]["belly"] = round(says(m, x[i, 0]).item(), 4)
    (cf.SIT / f"name_scores_v{VERSION}.json").write_text(json.dumps(cats))
    torch.save(learn(x, belly, stay), cf.SIT / "name_model.pt")
    right = collections.Counter(c["who"] for c in cats if (c["belly"] >= .5) == (c["who"] == "belly"))
    print(f"version 4 sees {len(cats)} of {everyone}. Right: Belly {right['belly']} of {int(belly.sum())}, Miso {right['miso']} of {int((1 - belly).sum())}")
    print("DONE", flush=True)
