"""Let the Belly vs Miso model guess the unsorted crops, so you only fix its mistakes.

    uv run old/presort.py          # 1. guess: fills check_belly / check_miso / check_unsure
                               # 2. you: open those folders, drag wrong ones to the right folder,
                               #    junk (not a cat, blurry) into a folder named junk
    uv run old/presort.py --done   # 3. moves check_belly -> cat_belly, check_miso -> cat_miso

Works on crops/<day>/cat_both and crops/<day>/cat (the photos with more than one cat, or no name).
The crops stay in cat_both / cat (hard links, no extra disk space), so crop_cats.py won't cut them again.
A crop already in cat_belly, cat_miso, junk or a check_ folder is skipped, so it's safe to run again.
"""
import os
import sys
from pathlib import Path

from ultralytics import YOLO

DATA = Path.home() / "Pictures" / "cat_data"
WHO = Path(__file__).parents[1] / "runs/classify/runs/belly_vs_miso/weights/best.pt"  # from train_cats.py
SURE = 0.8  # below this the crop goes to check_unsure (same as collect_frames.py)
UNSORTED = ["cat_both", "cat"]
DONE_IN = ["cat_belly", "cat_miso", "junk", "check_belly", "check_miso", "check_unsure"]

if "--done" in sys.argv:
    for day in sorted((DATA / "crops").iterdir()):
        for name in ["belly", "miso"]:
            check, final = day / f"check_{name}", day / f"cat_{name}"
            files = sorted(check.glob("*.jpg")) if check.exists() else []
            final.mkdir(exist_ok=True)
            for f in files:
                f.rename(final / f.name)
            if files:
                print(f"{day.name}: {len(files)} -> cat_{name}")
    print("Done. Next: uv run old/make_dataset.py, then uv run old/train_cats.py")
    sys.exit()

who = YOLO(str(WHO))
counts = {"check_belly": 0, "check_miso": 0, "check_unsure": 0}
for day in sorted((DATA / "crops").iterdir()):
    done = {f.name for d in DONE_IN for f in (day / d).glob("*.jpg")}
    todo = [f for u in UNSORTED for f in sorted((day / u).glob("*.jpg")) if f.name not in done]
    if not todo:
        continue
    for f, r in zip(todo, who([str(f) for f in todo], imgsz=224, stream=True, verbose=False)):
        guess, conf = r.names[r.probs.top1], r.probs.top1conf.item()
        folder = day / ("check_unsure" if conf < SURE else "check_" + guess.removeprefix("cat_"))
        folder.mkdir(exist_ok=True)
        os.link(f, folder / f.name)
        counts[folder.name] += 1
    print(f"{day.name}: {len(todo)} crops guessed", flush=True)

print(", ".join(f"{k}: {v}" for k, v in counts.items()))
print("Now check those folders in crops/<day>/, then run: uv run old/presort.py --done")
