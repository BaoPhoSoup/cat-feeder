"""Fine-tune YOLO to find your cats in your room. Run this on the Mac, it would take far too long on the Pi.

    python -m server.train.train_cat_detector                       # needs yolo_cat/ (from train/prepare_training_photos.py) and weights/yolo26s.pt
    python -m server.train.train_cat_detector --epochs 1            # quick try-out

Starts from yolo26s.pt, so it keeps what it already knows about cats. The best version is saved as yolo_cats.pt.
It only knows one thing, "cat", which is class 0 (in yolo26s.pt a cat is class 15). Next: python -m server.validate.validate_cat_detector
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from server import REPO


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--data", type=Path, default=REPO / "yolo_cat")
    args.add_argument("--epochs", type=int, default=20, help="most times through all the photos")
    args.add_argument("--patience", type=int, default=5, help="stop after this many rounds without a better score on the validation photos")
    args.add_argument("--imgsz", type=int, default=640, help="keep the same as IMGSZ in collect_frames.py")
    args.add_argument("--batch", type=int, default=8, help="photos at once: lower it if memory runs out")
    args.add_argument("--last", action="store_true", help="keep the last round, not the one that did best on the check photos: "
                      "then those photos had no say in the training and the test stays fair")
    args.add_argument("--out", type=Path, default=REPO / "weights/yolo_cats.pt")
    args = args.parse_args()
    device = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}" + (" (no graphics chip found, this will be slow)" if device == "cpu" else ""))
    model = YOLO(str(REPO / "weights/yolo26s.pt"))
    model.train(data=str((args.data / "data.yaml").resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, patience=0 if args.last else args.patience,
                close_mosaic=min(5, args.epochs // 4),  # the last rounds use whole photos instead of 4 mixed together
                freeze=10,  # keep the first layers as they are: safer with only a few hundred photos
                project=str((REPO / "runs/yolo_cats").resolve()))
    shutil.copy(model.trainer.last if args.last else model.trainer.best, args.out)
    print(f"Saved {args.out}")
