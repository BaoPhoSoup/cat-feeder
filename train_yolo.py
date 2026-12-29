"""Fine-tune YOLO to find your cats in your room. Run this on the Mac, it would take far too long on the Pi.

    python train_yolo.py                       # needs yolo_cat/ (from make_box_dataset.py) and yolo26s.pt next to it
    python train_yolo.py --epochs 1            # quick try-out

Starts from yolo26s.pt, so it keeps what it already knows about cats. The best version is saved as yolo_cats.pt.
It only knows one thing, "cat", which is class 0 (in yolo26s.pt a cat is class 15). Next: python score_yolo.py
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

HERE = Path(__file__).parent

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--data", type=Path, default=HERE / "yolo_cat")
    args.add_argument("--epochs", type=int, default=20, help="most times through all the photos")
    args.add_argument("--patience", type=int, default=5, help="stop after this many rounds without a better score on the validation photos")
    args.add_argument("--imgsz", type=int, default=640, help="keep the same as IMGSZ in detect_test.py")
    args.add_argument("--batch", type=int, default=8, help="photos at once: lower it if memory runs out")
    args.add_argument("--last", action="store_true", help="keep the last round, not the one that did best on the check photos: "
                      "then those photos had no say in the training and the test stays fair")
    args.add_argument("--out", type=Path, default=HERE / "yolo_cats.pt")
    args = args.parse_args()
    device = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}" + (" (no graphics chip found, this will be slow)" if device == "cpu" else ""))
    model = YOLO(str(HERE / "yolo26s.pt"))
    model.train(data=str((args.data / "data.yaml").resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, patience=0 if args.last else args.patience,
                close_mosaic=min(5, args.epochs // 4),  # the last rounds use whole photos instead of 4 mixed together
                freeze=10,  # keep the first layers as they are: safer with only a few hundred photos
                project=str((HERE / "runs/yolo_cats").resolve()))
    shutil.copy(model.trainer.last if args.last else model.trainer.best, args.out)
    print(f"Saved {args.out}")
