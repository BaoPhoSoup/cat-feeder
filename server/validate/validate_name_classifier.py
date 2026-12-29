"""Tests the name model on 28 December, a day it never saw: does it know Belly from Miso? Run it right after train/train_name_classifier.py.

Once per picture, and once per stay: the average of a stay with 3 pictures or more. Below 80% sure it gives no name, like on the camera.

    ~/venv/bin/python -m server.validate.validate_name_classifier     # tests the VERSION in train/train_name_classifier.py, writes cat_data/sit/name_scores_v2.json
"""
import collections
import json

import torch

from server.data_curation.label_sitting import label_queue as cf
from server.train import train_name_classifier as names

SURE, PICTURES = .8, 3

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
