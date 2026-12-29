"""Cat detector model: is there a cat, and where?"""
from ultralytics import YOLO

from models import IN_USE, WEIGHTS

model = YOLO(str(WEIGHTS / f"{IN_USE['cat_detector']}_ncnn_model"), task="detect")
# This format is about 2.5x faster on the Pi and finds the same cats. After a new training, make it with:
# YOLO("weights/<name>.pt").export(format="ncnn", imgsz=(384, 640))
CAT_CLASS = next(k for k, name in model.names.items() if name == "cat")  # 0 in ours, 15 in yolo26s
MIN_CONF = 0.5 if len(model.names) == 1 else 0.1  # ours is surer of real cats, so a higher cutoff removes wrong boxes
IMGSZ = (384, 640)  # height, width: fixed when the fast format is made. 960 found far-away cats better but was ~2x slower. Raise again if far cats get missed


def find_cats(img):
    """Every cat in the picture: the boxes in pixels, and how sure it is of each."""
    return model(img, classes=[CAT_CLASS], imgsz=IMGSZ, conf=MIN_CONF, verbose=False)[0]
