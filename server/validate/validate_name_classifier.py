"""Tests the name model on 28 December, a day it never saw: does it know Belly from Miso? Run it right after train/train_name_classifier.py.

Once per picture, once per stay (the average of a stay with 3 pictures or more), and once per sitting cat. Below 80% sure a stay gets no name.

    ~/venv/bin/python -m server.validate.validate_name_classifier     # tests the VERSION in train/train_name_classifier.py, writes cat_data/sit/name_scores_v2.json
"""
import collections
import json

import torch

from server.data_curation.label_sitting import label_queue as cf
from server.train import train_name_classifier as names
from server.train.train_sitting_classifier import pose_label

SURE, PICTURES = .8, 3


def sitting_cats():
    """Every cat of the test day that you called sitting, with its name."""
    yours, claude, named = cf.load("your_sitting.json"), cf.load("claude_pose.json"), cf.load("spread_names.json")
    sits = [c for c in cf.cats() if c["time"].startswith(cf.TEST_DAY) and pose_label(c["id"], yours, claude) == "sitting"]
    return [{**c, "who": n["who"]} for c in sits for n in named if n["photo"] == c["photo"] and cf.overlap(n["box"], c["box"]) >= 0.6]


if __name__ == "__main__":
    m = torch.load(cf.SIT / f"name_model_v{names.VERSION}.pt")
    cats, x = names.describe_cats(json.loads((cf.SIT / f"label_versions/name_v{names.VERSION}.json").read_text())["test"])
    stays = collections.defaultdict(list)
    for c, one in zip(cats, x):
        c["belly"] = round(names.belly_score(m, one[0]).item(), 4)
        stays[c["group"]].append(c)
    (cf.SIT / f"name_scores_v{names.VERSION}.json").write_text(json.dumps(cats))
    for who in ("belly", "miso"):
        mine = [c for c in cats if c["who"] == who]
        print(f"{who}: {sum((c['belly'] >= .5) == (who == 'belly') for c in mine)} of {len(mine)} pictures right", flush=True)
    long = [s for s in stays.values() if len(s) >= PICTURES]
    mean = [(sum(c["belly"] for c in s) / len(s), s[0]["who"]) for s in long]
    named = [(b >= .5) == (who == "belly") for b, who in mean if max(b, 1 - b) >= SURE]
    print(f"stays with {PICTURES} pictures or more: {len(long)}, got a name: {len(named)}, right name: {sum(named)}", flush=True)
    sits, x = names.describe_cats(sitting_cats())
    print(f"sitting cats, one picture: {sum((names.belly_score(m, one[0]).item() >= .5) == (c['who'] == 'belly') for c, one in zip(sits, x))} of {len(sits)} right", flush=True)
