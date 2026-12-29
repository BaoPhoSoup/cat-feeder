"""Train a Belly vs Miso classifier on the crops, then score it on the check set (val).

    uv run old/make_dataset.py   # first, whenever crops changed
    uv run old/train_cats.py

The model goes to runs/<name>/weights/best.pt.
Every check crop it gets wrong is linked into cat_data/results/<name>/wrong/,
named <true cat>_as_<guess>_<confidence>_<photo>.jpg: often that's a mislabelled crop.
"""
import os
from pathlib import Path

from ultralytics import YOLO

DATA = Path.home() / "Pictures" / "cat_data"

model = YOLO("weights/yolo11n-cls.pt")  # small classifier pretrained on ImageNet; we only teach it 2 cats
model.train(data=str(DATA / "dataset"), epochs=5, imgsz=224, batch=32, device="cpu",
            workers=2, project="runs", name="belly_vs_miso", plots=False)

run = Path(model.trainer.save_dir)
best = YOLO(str(run / "weights" / "best.pt"))
wrong = DATA / "results" / run.name / "wrong"
wrong.mkdir(parents=True, exist_ok=True)

print(f"\nScore on the check set ({run.name}):")
for cat_dir in sorted((DATA / "dataset" / "val").iterdir()):
    files = sorted(cat_dir.glob("*.jpg"))
    right = 0
    for f, r in zip(files, best([str(f) for f in files], imgsz=224, stream=True, verbose=False)):
        guess, conf = r.names[r.probs.top1], r.probs.top1conf.item()
        if guess == cat_dir.name:
            right += 1
        else:
            os.link(f, wrong / f"{cat_dir.name}_as_{guess}_{conf * 100:.0f}_{f.name}")
    print(f"  {cat_dir.name}: {right}/{len(files)} right ({right / len(files):.0%})")
print(f"Wrong guesses: {wrong}")
