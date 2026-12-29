"""Trains the small model that says who a cat is: Belly or Miso. Graphics card, a few minutes. Qwen pauses while it runs.

DINOv2 (a ready-made model from Meta) turns each cat into 384 numbers. We only learn which numbers mean Belly.
Names come from label_same_spot.py: a name you gave, on every photo where that cat stayed in the same spot. Running cats aren't in there.
At most 6 pictures per stay, or one long nap would count hundreds of times. Only cats that our detector sees too:
the older labels took an empty tunnel for a cat 198 times.
It never learns from 28 December (TEST_DAY). validate/validate_name_classifier.py tests it on that day.

    ~/venv/bin/python -m server.train.train_name_classifier     # writes cat_data/sit/name_model_v2.pt and label_versions/name_v2.json
"""
import collections
import datetime as dt
import json

import cv2
import torch
from ultralytics import YOLO

from server import DETECTOR
from server.data_curation.label_names import label_same_spot as sn
from server.data_curation.label_sitting import label_queue as cf

VERSION = 2
STAY = 6  # pictures of one stay, at most
SMALLEST, SURE = 80, 0.5  # pixels, and the same cutoff as the camera
MEAN, STD = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)


def pick_pictures():
    stays = collections.defaultdict(list)
    for c in sorted(cf.load("spread_names.json"), key=lambda c: c["time"]):
        if sn.size(c) >= SMALLEST:
            stays[c["group"]].append(c)
    cats = [s[len(s) * k // n] for s in stays.values() for n in [min(len(s), STAY)] for k in range(n)]
    return sorted(cats, key=lambda c: c["time"])


def brighten(img):
    """More contrast, because the room is often dark."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2, (4, 4)).apply(lab[..., 0])
    return (torch.from_numpy(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)).permute(2, 0, 1) / 255 - MEAN) / STD


def describe_cats(cats):
    """Each cat -> its numbers, and the same for its mirror image. Cats that our detector doesn't see are dropped."""
    detector = YOLO(str(DETECTOR))
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().cuda()
    kept, numbers = [], []
    for c in cats:
        img = cf.load_picture(c)
        h, w = img.shape[:2]
        found = detector(img, imgsz=(384, 640), conf=SURE, device=0, verbose=False)[0].boxes.xyxy.tolist()
        if not any(cf.overlap([x1 / w, y1 / h, x2 / w, y2 / h], c["box"]) >= 0.4 for x1, y1, x2, y2 in found):
            continue
        cat = cf.cut_out_cat(img, c["box"], 224)
        with torch.no_grad():
            numbers.append(dino(torch.stack([brighten(cat), brighten(cat[:, ::-1])]).cuda()).float().cpu())
        kept.append(c)
    return kept, torch.stack(numbers)


def train_belly_or_miso(x, belly, stay):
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


def belly_score(m, x):
    """How sure it is that this is Belly, 0 to 1."""
    return torch.sigmoid((x - m["mean"]) / m["std"] @ m["a"] + m["b"])


def weigh_pictures(cats):
    """Is it Belly (1) or Miso (0), and how much does each picture count? A long stay counts less per picture."""
    n = collections.Counter(c["group"] for c in cats)
    return torch.tensor([float(c["who"] == "belly") for c in cats]), torch.tensor([n[c["group"]] ** -.5 for c in cats])


def split_days(cats):
    """Pictures to learn from, and pictures of the test day. 30 minutes around the test day stay out of both."""
    start = dt.datetime.fromisoformat(cf.TEST_DAY)
    hours = [(c, (dt.datetime.fromisoformat(c["time"]) - start).total_seconds() / 3600) for c in cats]
    return [c for c, h in hours if h < -.5 or h >= 24.5], [c for c, h in hours if 0 <= h < 24]


if __name__ == "__main__":
    learn, test = split_days(pick_pictures())
    saved = cf.SIT / f"label_versions/name_v{VERSION}.json"  # the exact labels of this version
    saved.unlink(missing_ok=True)
    saved.write_text(json.dumps({"training": learn, "test": test}))
    print("training", len(learn), "test", len(test), dict(collections.Counter(c["who"] for c in learn)), flush=True)
    cats, x = describe_cats(learn)
    torch.save(train_belly_or_miso(x, *weigh_pictures(cats)), cf.SIT / f"name_model_v{VERSION}.pt")
    print("DONE. Next: python -m server.validate.validate_name_classifier", flush=True)
