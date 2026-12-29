"""The exam every new cat finder takes: same photos, same rules, pass or fail.

    python -m server.validate.validate_cat_detector weights/yolo_cats_v2.pt weights/yolo_cats_v3.pt      # first = the one in use, the others want its place
    python -m server.validate.validate_cat_detector ... --show                           # also save pictures of every miss and wrong box

Photos and answers are in cat_data/tests/<name>/. No version may train on them: train/prepare_training_photos.py --held-back
leaves out the times in cat_data/tests/held_back.txt.
In the answers, 0 = a cat that must be found, 1 = only an ear, a tail or a bit of back: not counted, found or not.
A cat counts as found if a box overlaps it by at least half. Any box that isn't on a cat is a wrong box.

PASS = all three targets below (set in REPORT.md before any training).
TAKES OVER = passes, finds at least as many cats, has no more photos with a wrong box, and is better on one of the two.
"""
import argparse
import csv
import os
import platform
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

FOUND, WRONG, SECONDS = 0.90, 0.05, 1.0  # targets: cats found, photos with a wrong box, seconds per scan on the Pi
DATA = Path(os.environ.get("CAT_DATA", Path.home() / "Pictures" / "cat_data"))
ON_PI = platform.machine() == "aarch64"


def overlap(a, b, of_a=False):
    """0 = apart, 1 = the same box. of_a: how much of box a lies inside box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    size = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return w * h / (size(a) if of_a else size(a) + size(b) - w * h)


def read_answers(photo, w, h):
    cats, parts = [], []
    for row in (photo.parents[1] / "labels" / f"{photo.stem}.txt").read_text().splitlines():
        kind, x, y, bw, bh = (float(v) for v in row.split())
        (parts if kind else cats).append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return cats, parts


def score_version(file, photos, args):
    """Returns the cats found and the photos with a wrong box, as sets, so two versions can be compared cat by cat."""
    model = YOLO(str(file))
    cat = next(k for k, name in model.names.items() if name == "cat")  # 15 in the old one, 0 in ours
    conf = args.conf or (0.4 if len(model.names) == 1 else 0.1)  # the cutoffs in live use
    total, found, wrong, seconds = 0, set(), set(), []
    for p in photos:
        img = cv2.imread(str(p))
        cats, parts = read_answers(p, img.shape[1], img.shape[0])
        t = time.time()
        left = model(img, classes=[cat], imgsz=args.imgsz, conf=conf, verbose=False)[0].boxes.xyxy.tolist()
        seconds.append(time.time() - t)
        total += len(cats)
        missed = []
        for i, c in enumerate(cats):
            best = max(left, key=lambda b: overlap(b, c), default=None)
            if best and overlap(best, c) >= 0.5:
                found.add((p, i))
                left.remove(best)
            else:
                missed.append(c)
        left = [b for b in left if not any(overlap(b, c, of_a=True) >= 0.5 for c in parts)]
        if left:
            wrong.add(p)
        if args.show and (left or missed):
            for boxes, color in ((missed, (0, 255, 255)), (left, (0, 0, 255))):  # yellow = missed cat, red = wrong box
                for b in boxes:
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 4)
            out = DATA / "results" / f"exam_{file.stem}"
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{p.stem}.jpg"), img)
    return total, found, wrong, sorted(seconds)[len(seconds) // 2]


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("models", type=Path, nargs="+")
    args.add_argument("--imgsz", type=int, default=640, help="same as collect_frames.py")
    args.add_argument("--conf", type=float, help="cutoff for all models, instead of the ones in live use")
    args.add_argument("--every", type=int, default=1, help="only every 10th photo, for example: enough to measure the speed")
    args.add_argument("--show", action="store_true", help="save pictures of the mistakes in cat_data/results/")
    args = args.parse_args()
    tests = {t.name: sorted((t / "images").glob("*.jpg"))[::args.every] for t in sorted((DATA / "tests").glob("*/"))}
    if not any(tests.values()):
        raise SystemExit(f"No test photos in {DATA / 'tests'}")
    all_photos, first = [p for photos in tests.values() for p in photos], None
    for m in args.models:
        total, found, wrong, speed = score_version(m, all_photos, args)
        print(f"\n{m.name}")
        for name, photos in [*tests.items(), ("all together", all_photos)]:
            here = set(photos)
            n = total if photos is all_photos else sum(len(read_answers(p, 1, 1)[0]) for p in photos)
            f, w = sum(p in here for p, _ in found), len(wrong & here)
            print(f"  {name:12s} cats found {f}/{n} ({f / max(n, 1):.0%}) | photos with a wrong box {w}/{len(photos)} ({w / len(photos):.0%})")
            if args.every == 1:
                log = DATA / "tests/scores.csv"
                new = not log.exists()
                with log.open("a", newline="") as fh:
                    row = csv.writer(fh)
                    if new:
                        row.writerow("when model test cutoff cats found photos wrong seconds machine".split())
                    row.writerow([time.strftime("%F %T"), m.name, name, args.conf or "live", n, f, len(photos), w, f"{speed:.3f}", platform.machine()])
        good = {"cats found": len(found) >= FOUND * total, "wrong boxes": len(wrong) <= WRONG * len(all_photos)}
        if ON_PI:
            good["speed"] = speed <= SECONDS
        print(f"  {speed:.2f} s per scan" + ("" if ON_PI else " (not on the Pi: test the speed there)"))
        print("  " + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in good.items()))
        if first is None:
            first = found, wrong
            continue
        old_found, old_wrong = first
        better = len(found) > len(old_found) or len(wrong) < len(old_wrong)
        no_worse = len(found) >= len(old_found) and len(wrong) <= len(old_wrong)
        print(f"  against {args.models[0].name}: finds {len(found - old_found)} cats it missed, misses {len(old_found - found)} cats it found"
              f" | wrong boxes in {len(wrong - old_wrong)} new photos, gone in {len(old_wrong - wrong)}")
        print("  TAKES OVER" if all(good.values()) and better and no_worse else "  STAYS OUT: the one in use is kept")
