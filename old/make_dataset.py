"""Build cat_data/dataset/{train,val}/{cat_belly,cat_miso} from the crops, for train_cats.py.

    uv run old/make_dataset.py

Every 5th minute of each session goes to val (the check set), the rest to train.
Photos 1 second apart are near-twins, so splitting by minute keeps twins on the same side
while val still gets a bit of every part of the session.
Uses hard links (no extra disk space) and is rebuilt from scratch each run,
so moving or deleting crops in crops/ is picked up next time.
"""
import os
import shutil
from pathlib import Path

DATA = Path.home() / "Pictures" / "cat_data"
CATS = ["cat_belly", "cat_miso"]

out = DATA / "dataset"
shutil.rmtree(out, ignore_errors=True)
for cat in CATS:
    counts = {"train": 0, "val": 0}
    for crop in sorted((DATA / "crops").glob(f"*/{cat}/*.jpg")):
        minute = int(crop.name[5:9])  # 1220_162439_0.jpg -> 1624
        split = "val" if minute % 5 == 4 else "train"
        folder = out / split / cat
        folder.mkdir(parents=True, exist_ok=True)
        os.link(crop, folder / f"{crop.parent.parent.name}_{crop.name}")  # day in the name: no clashes
        counts[split] += 1
    print(f"{cat}: {counts['train']} train, {counts['val']} val")
