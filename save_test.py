import time
from pathlib import Path

import cv2
from picamera2 import Picamera2
from ultralytics import YOLO

SAVE_TO = Path.home() / "Pictures" / "cat_data" / "photos"  # one folder per day

cam = Picamera2()
cam.configure(cam.create_still_configuration(main={"size": (2304, 1296), "format": "RGB888"}))
cam.start()
model = YOLO("yolo26s.pt")

while True:
    result = model(cam.capture_array(), classes=[15], conf=0.2, verbose=False)[0]  # 15 = cat, same settings as detect_test.py
    folder = SAVE_TO / time.strftime("%Y-%m-%d") / ("cat" if len(result.boxes) else "no_cat")
    folder.mkdir(parents=True, exist_ok=True)
    photo = folder / time.strftime("%m%d_%H%M%S.jpg")
    cv2.imwrite(str(photo), result.orig_img)  # clean photo, no boxes
    print("saved", photo)
    time.sleep(5)
