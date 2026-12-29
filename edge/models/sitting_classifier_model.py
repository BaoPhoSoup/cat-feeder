"""Sitting classifier model: is the cat sitting, lying down or moving? Runs on every cat in every look."""
import cv2
import numpy as np

from models import IN_USE, load_small_model

model = load_small_model(IN_USE["sitting_classifier"])
ANSWERS = "lying_down", "moving", "sitting"  # in the order the model gives them


def cut_out_cat(img, x1, y1, x2, y2, size=224):
    """A square picture around the whole cat, gray where it sticks out of the photo. The same as in label_queue.py, which cut the training pictures."""
    r = 0.6 * max(x2 - x1, y2 - y1)
    left, top, side = int((x1 + x2) / 2 - r), int((y1 + y2) / 2 - r), int(2 * r)
    out = np.full((side, side, 3), 114, np.uint8)
    part = img[max(top, 0):top + side, max(left, 0):left + side]
    y, x = max(-top, 0), max(-left, 0)
    out[y:y + part.shape[0], x:x + part.shape[1]] = part
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def classify_pose(cat):
    """How sure it is of each: {"lying_down": 0.05, "moving": 0.02, "sitting": 0.93}. cat: a picture from cut_out_cat()."""
    return dict(zip(ANSWERS, model(cv2.cvtColor(cat, cv2.COLOR_BGR2RGB) / 255)))
