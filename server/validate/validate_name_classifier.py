"""Tests the name model: does it know Belly from Miso? Run it right after train/train_name_classifier.py.

Whole visits are split into 5 parts, and every cat is tested once, by a model that never saw its visit.
So it tests the way of training. The model that is used learns from all the parts.

    ~/venv/bin/python -m server.validate.validate_name_classifier     # writes cat_data/sit/name_scores_v1.json, for the VERSION in train/train_name_classifier.py
"""
import collections
import datetime as dt
import json
import random

import torch

from server.data_curation.label_sitting import label_queue as cf
from server.train import train_name_classifier as names

PARTS, VISIT = 5, 1800  # more than 30 minutes without a cat: a new visit


def split_visits(cats):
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


if __name__ == "__main__":
    cats = names.pick_pictures()
    split_visits(cats)
    everyone = len(cats)
    cats, x = names.describe_cats(cats)
    belly, stay = names.weigh_pictures(cats)
    part = torch.tensor([c["part"] for c in cats])
    for p in range(PARTS):
        m = names.train_belly_or_miso(x[part != p], belly[part != p], stay[part != p])
        for i in (part == p).nonzero().flatten().tolist():
            cats[i]["belly"] = round(names.belly_score(m, x[i, 0]).item(), 4)
    (cf.SIT / f"name_scores_v{names.VERSION}.json").write_text(json.dumps(cats))
    right = collections.Counter(c["who"] for c in cats if (c["belly"] >= .5) == (c["who"] == "belly"))
    print(f"our detector sees {len(cats)} of {everyone}. Right: Belly {right['belly']} of {int(belly.sum())}, Miso {right['miso']} of {int((1 - belly).sum())}")
