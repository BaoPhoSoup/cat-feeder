"""Cut every cat out of the saved photos, ready for training Belly vs Miso.

    uv run old/crop_cats.py              # today's photos
    uv run old/crop_cats.py 2026-12-20   # one day

photos/<day>/cat_belly/1220_162439.jpg  ->  crops/<day>/cat_belly/1220_162439_0.jpg
Folders named after one cat keep only the biggest cat per photo (only that cat was in the room).
Other folders (cat_both, cat) keep every cat: those crops still need sorting by hand.
Run it again any time: photos that already have crops are skipped.
"""
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

DATA = Path.home() / "Pictures" / "cat_data"
ONE_CAT = {"cat_belly", "cat_miso"}
MIN_SIDE = 120  # px: smaller cats are too far away to tell apart
PAD = 0.1  # keep 10% extra around the box so ears and tails aren't cut off

day = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d")
model = YOLO("weights/yolo26s.pt")

for folder in sorted((DATA / "photos" / day).iterdir()):
    if folder.name == "no_cat":
        continue
    out = DATA / "crops" / day / folder.name
    out.mkdir(parents=True, exist_ok=True)
    kept = skipped = 0
    for photo in sorted(folder.glob("*.jpg")):
        if any(out.glob(photo.stem + "_*.jpg")):
            continue  # done on an earlier run
        img = cv2.imread(str(photo))
        boxes = model(img, classes=[15], conf=0.4, verbose=False)[0].boxes.xyxy.int().tolist()  # 15 = cat
        boxes = [b for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE]
        if folder.name in ONE_CAT:
            boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[-1:]  # biggest only
        if not boxes:
            skipped += 1
        h, w = img.shape[:2]
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            px, py = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
            crop = img[max(y1 - py, 0):min(y2 + py, h), max(x1 - px, 0):min(x2 + px, w)]
            cv2.imwrite(str(out / f"{photo.stem}_{i}.jpg"), crop)
            kept += 1
    print(f"{folder.name}: {kept} crops, {skipped} photos had no clear cat", flush=True)
