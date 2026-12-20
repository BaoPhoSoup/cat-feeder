import logging
import sys
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response
from picamera2 import Picamera2
from ultralytics import YOLO

cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (4608 , 2592), "format": "RGB888"}))
cam.start()
model = YOLO("yolo26s.pt")  # "s" finds small / far-away cats that "n" misses
IMGSZ = 640  # 320 shrinks the picture too much: a cat across the room becomes a few pixels
SAVE_TO = Path.home() / "Pictures" / "cat_data" / "photos"  # one folder per day
CAT = sys.argv[1] if len(sys.argv) > 1 else None  # e.g. "cat_miso": only that cat is in the room
SAVE_EVERY = 1 if CAT else 5  # seconds between saved photos
app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # hide the line printed for every frame request

latest = None  # newest JPEG, shared by every viewer
raw = None  # newest camera image, before boxes are drawn, for the detector
boxes = []  # newest cat boxes: (x1, y1, x2, y2, confidence)
stats = {"frames": 0, "cats": 0, "served": 0, "detects": 0}


def camera_loop():
    """Capture, draw the latest boxes, encode. Never waits for YOLO, so the video stays smooth."""
    global latest, raw
    while True:
        try:
            img = cam.capture_array()
            raw = img.copy()
            for x1, y1, x2, y2, conf in boxes:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(img, f"cat {conf:.0%}", (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            latest = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            stats["frames"] += 1
        except Exception as e:  # print the problem instead of silently stopping the camera
            print(f"[camera] ERROR: {e!r}", flush=True)
            time.sleep(1)


def save_photo(r):
    """Save the clean photo (no boxes, so other models can be tested on it).
    With a cat name: into <day>/<cat name>/. Without: into <day>/cat/ or <day>/no_cat/."""
    folder = SAVE_TO / time.strftime("%Y-%m-%d") / (CAT or ("cat" if len(r.boxes) else "no_cat"))
    folder.mkdir(parents=True, exist_ok=True)
    photo = folder / time.strftime("%m%d_%H%M%S.jpg")
    if not cv2.imwrite(str(photo), cv2.resize(r.orig_img, (2304, 1296))):
        raise OSError(f"could not save {photo}")


def detect_loop():
    """Runs YOLO as fast as the Pi allows (about 1-2 times a second) on the newest frame."""
    global boxes
    last_save = 0
    while True:
        if raw is None:
            time.sleep(0.1)
            continue
        try:
            r = model(raw, classes=[15], imgsz=IMGSZ, conf=0.2, verbose=False)[0]  # 15 = cat
            boxes = [(*map(int, b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
            stats["cats"] = len(boxes)
            stats["detects"] += 1
            if CAT and not boxes:
                continue  # labelled session: only keep photos where a cat was seen
            if time.time() - last_save >= SAVE_EVERY:
                last_save = time.time()
                save_photo(r)
        except Exception as e:
            print(f"[detect] ERROR: {e!r}", flush=True)
            time.sleep(1)


def status_loop():
    """Every 5 seconds print how fast the camera runs and how many frames browsers fetched."""
    last = dict(stats)
    while True:
        time.sleep(5)
        cam_fps = (stats["frames"] - last["frames"]) / 5
        web_fps = (stats["served"] - last["served"]) / 5
        det_fps = (stats["detects"] - last["detects"]) / 5
        size = len(latest) // 1024 if latest else 0
        print(f"[status] camera {cam_fps:.1f} fps | sent to browsers {web_fps:.1f} fps | "
              f"YOLO {det_fps:.1f}/s | frame {size} KB | cats seen {stats['cats']}", flush=True)
        last = dict(stats)


PAGE = """<html><head><title>Cat cam</title></head>
<body style="margin:0;background:#000;color:#0f0;font:14px monospace">
<img id="cam" style="width:100%;height:auto;display:block">
<div id="dbg" style="position:fixed;top:8px;left:8px;background:#000a;padding:4px 8px"></div>
<script>
  // Ask for one frame, show it, then ask for the next. The browser never gets more than it can draw.
  const cam = document.getElementById("cam"), dbg = document.getElementById("dbg");
  let got = 0, errors = 0, last = "-", t0 = performance.now(), fps = 0;
  async function next() {
    try {
      const r = await fetch("/frame.jpg?t=" + Date.now(), {cache: "no-store"});
      if (!r.ok) throw new Error("HTTP " + r.status);
      const url = URL.createObjectURL(await r.blob());
      cam.onload = () => URL.revokeObjectURL(url);  // free the old frame's memory
      cam.src = url;
      got++;
    } catch (e) {
      errors++; last = e.message;
      await new Promise(ok => setTimeout(ok, 1000));  // wait a second, then try again
    }
    setTimeout(next, 0);
  }
  setInterval(() => {
    const now = performance.now();
    fps = (got / ((now - t0) / 1000)).toFixed(1);
    dbg.textContent = `frames ${got} | ${fps} fps | errors ${errors} | last error: ${last}`;
  }, 1000);
  next();
</script>
</body></html>"""


@app.route("/")
def page():
    return PAGE


@app.route("/frame.jpg")
def frame():
    stats["served"] += 1
    return Response(latest or b"", mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


threading.Thread(target=camera_loop, daemon=True).start()
threading.Thread(target=detect_loop, daemon=True).start()
threading.Thread(target=status_loop, daemon=True).start()
print(f"Saving {CAT} photos every {SAVE_EVERY}s" if CAT else "Saving cat / no_cat photos every 5s", flush=True)
print("Open http://192.168.1.198:8000 in your browser", flush=True)
app.run(host="0.0.0.0", port=8000, threaded=True)
