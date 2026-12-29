"""Sitting classifier model: is the cat sitting, lying down or moving? The camera doesn't use this yet.

Its model file is the last.pt of server/train/train_sitting_classifier.py. Put it in weights/ as sitting_v3.pt first.
"""
import cv2
import numpy as np
from ultralytics import YOLO

from models import IN_USE, WEIGHTS

model = YOLO(str(WEIGHTS / f"{IN_USE['sitting_classifier']}.pt"))


def cut_out_cat(img, x1, y1, x2, y2, size=224):
    """A square picture around the whole cat, gray where it sticks out of the photo. The same as in label_queue.py, which cut the training pictures."""
    r = 0.6 * max(x2 - x1, y2 - y1)
    left, top, side = int((x1 + x2) / 2 - r), int((y1 + y2) / 2 - r), int(2 * r)
    out = np.full((side, side, 3), 114, np.uint8)
    part = img[max(top, 0):top + side, max(left, 0):left + side]
    y, x = max(-top, 0), max(-left, 0)
    out[y:y + part.shape[0], x:x + part.shape[1]] = part
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def classify_pose(img, x1, y1, x2, y2):
    """What one cat is doing, and how sure the model is."""
    p = model(cut_out_cat(img, x1, y1, x2, y2), imgsz=224, verbose=False)[0].probs
    return model.names[p.top1], float(p.top1conf)
