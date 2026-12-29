"""Name classifier model: Belly or Miso? Still the first one, from 20 December."""
from ultralytics import YOLO

from models import REPO

WHO = REPO / "runs/classify/runs/belly_vs_miso/weights/best.pt"  # Belly vs Miso model from train_cats.py
who = YOLO(str(WHO)) if WHO.exists() else None
SURE = 0.8  # below this the label says "cat?" instead of a name
MIN_SIDE = 120  # px: smaller cats are too far away to name (same as crop_cats.py)


def name_cat(img, x1, y1, x2, y2, conf):
    """Label for one cat box: "Miso 93%" when the Belly vs Miso model is sure, else "cat 87%" / "cat?"."""
    if who is None or min(x2 - x1, y2 - y1) < MIN_SIDE:
        return f"cat {conf:.0%}"
    px, py = (x2 - x1) // 10, (y2 - y1) // 10  # same 10% padding as crop_cats.py
    crop = img[max(y1 - py, 0):y2 + py, max(x1 - px, 0):x2 + px]
    p = who(crop, imgsz=224, verbose=False)[0].probs
    if p.top1conf < SURE:
        return f"cat? {p.top1conf:.0%}"
    return f"{who.names[p.top1].removeprefix('cat_').title()} {p.top1conf:.0%}"
