"""Decides whether a cat is moving, from what the detector saw in each frame it looked at.

A cat is moving when a sure box is in a new place, or a sure box is gone, AND the picture there really changed.
The second part matters: the detector sometimes loses a sleeping cat for a moment, and that isn't movement.
People don't count, because only cat boxes are compared. Now and then a person is taken for a cat (see SURE).
"""
from collections import deque

import cv2
import numpy as np

SURE = 0.6  # one look this sure is enough. Test of 28 December: 0.6 caught 18 of 18 movements, 0.8 only 11. It sometimes takes a person for a cat: some extra frames, no harm
SAME_PLACE = 0.5  # boxes overlapping this much = the cat didn't move
REMEMBER = 10  # seconds: a cat seen here this recently didn't just arrive
CHANGED = 12  # brightness steps (0-255) a pixel must change to count
PART = 0.15  # share of the box that must have changed
APART = 0.8  # seconds: compare with a look at least this old. In a shorter time a slow cat hardly moves
WIDTH = 480  # px: small enough to compare quickly, big enough for a far-away cat


def overlap(a, b):
    """0 = apart, 1 = the same box."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


class MovingCatCheck:
    def __init__(self, sure=SURE):
        self.sure = sure
        self.looks = deque()  # (time, small gray picture, [(box, score)])

    def is_moving(self, now, img, cats):
        """img: the frame the detector looked at. cats: [((x1, y1, x2, y2), score)]. True = a cat is moving."""
        scale = WIDTH / img.shape[1]
        gray = cv2.cvtColor(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        while self.looks and now - self.looks[0][0] > REMEMBER:
            self.looks.popleft()
        answer = False
        older = [look for look in self.looks if now - look[0] >= APART]
        if older:
            _, before, cats_before = older[-1]
            seen = [box for _, _, cats_then in older for box, _ in cats_then]

            def changed(box):
                x1, y1, x2, y2 = (int(v * scale) for v in box)
                part = (slice(max(y1, 0), y2 + 1), slice(max(x1, 0), x2 + 1))
                diff = cv2.absdiff(gray[part], before[part])
                return diff.size > 0 and np.mean(diff > CHANGED) >= PART

            arrived = any(score >= self.sure and all(overlap(box, b) < SAME_PLACE for b in seen) and changed(box)
                          for box, score in cats)
            left = any(score >= self.sure and all(overlap(box, b) < SAME_PLACE for b, _ in cats) and changed(box)
                       for box, score in cats_before)
            answer = arrived or left
        self.looks.append((now, gray, cats))
        return answer
