"""The camera program on the Pi. It is always on: it films, runs the live models, shows the video, and collects the photos.

    uv run edge/collect_frames.py     # from the project folder, then open http://raspberrypi.local:8000

Around a moving cat it saves 3 frames a second (helpers/check_moving_cat.py decides that), otherwise one every 20 seconds.
The sync scripts then send the photos to the server, where data curation starts.
What the cats do, like "Miso sat down", goes out as events (helpers/find_events.py decides that, helpers/send_events.py sends them).
"""
import json
import logging
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, redirect
from libcamera import controls
from picamera2 import Picamera2

from helpers import pretend_feeder, queue_frames, send_events
from helpers.check_moving_cat import MovingCatCheck, overlap
from helpers.find_events import SAME_SPOT, CatEvents
from models import cat_detector_model, name_classifier_model, sitting_classifier_model

cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (2304 , 1296), "format": "RGB888"}))
cam.start()
cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})  # keep refocusing; without this the picture is blurry
SAVE_TO = Path.home() / "Pictures" / "cat_data" / "photos"  # one folder per day
BURST = SAVE_TO.with_name("burst")  # frames around a moving cat. The server keeps the best one of each second (pick_frames.py)
COLLECT_UNTIL = "2026-12-29"  # the last day it saves photos. The owner has enough until the camera has its new mount. Video, events and /record go on
PER_SECOND = 3  # frames a second around a moving cat
LOOK_EVERY = 1  # seconds between looks when nothing changes in the picture. When something changes, it looks right away
CHANGED = 16  # brightness steps (0-255) a pixel must change to count
SPOT = 120  # changed pixels next to each other, in a picture 461 pixels wide, that count as "something moved"
RUNS = SAVE_TO.with_name("runs")  # test recordings: every frame, whatever the detector says. Never train on these
STILL_ON = 5 * 60  # seconds between two "still on" events. Without them, a broken camera looks the same as no cats
NAME_TRIES = 10  # pictures of one cat for the name model. Still not sure = stop until the cat moves
RECORD_FOR = 5 * 60  # seconds. Open /record in the browser to start one. It stops by itself
CAT = sys.argv[1] if len(sys.argv) > 1 else None  # e.g. "cat_miso": only that cat is in the room
BEFORE = 5  # seconds to go back when a cat starts moving. These frames are kept in memory until then
AFTER = 5  # seconds to go on saving after the last movement
IDLE_EVERY = 20  # seconds between saved frames when no cat moves, for the cats the detector misses
SAVE_QUALITY = 85  # JPEG quality of saved photos: half the size of 95, and the cat finder and sitting model did as well in tests (29 December)
app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # hide the line printed for every frame request

latest = None  # newest JPEG, shared by every viewer
raw = None  # newest camera image, before boxes are drawn, and when it was taken
something_moved = threading.Event()  # wakes the detector
moved_at = 0  # when the picture last changed
record_until = 0  # a test recording runs until this time
boxes = []  # newest cat boxes: (x1, y1, x2, y2, label)
moving_at = 0  # when a cat was last seen moving
to_name = queue.Queue()  # the newest picture of a sitting or lying down cat without a name, one at a time: (box, picture)
named = queue.Queue()  # answers of the name model: (box, how sure it is Belly)
stats = {"frames": 0, "cats": 0, "served": 0, "detects": 0, "saved": 0, "batches": 0}


def shrink(img):
    """A tiny gray copy, quick to compare."""
    return cv2.GaussianBlur(cv2.cvtColor(img[::5, ::5].copy(), cv2.COLOR_BGR2GRAY), (5, 5), 0)


def picture_changed(now, before):
    """True when a spot in the picture changed: a cat, a person or a toy. Light that changes everywhere at once doesn't count."""
    diff = now.astype(np.int16) - before
    spots = (np.abs(diff - np.median(diff)) > CHANGED).astype(np.uint8)
    spots = cv2.dilate(cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
    return cv2.connectedComponentsWithStats(spots)[2][1:, cv2.CC_STAT_AREA].max(initial=0) >= SPOT


def camera_loop():
    """Capture, draw the latest boxes, encode. Never waits for YOLO, so the video stays smooth."""
    global latest, raw, moved_at
    before = deque(maxlen=4)  # tiny copies, 0.1 second apart
    while True:
        try:
            img = cam.capture_array()
            raw = img.copy(), time.time()
            if stats["frames"] % 3 == 0:
                before.append(shrink(raw[0]))
                if picture_changed(before[-1], before[0]):
                    moved_at = raw[1]
                    something_moved.set()
            for x1, y1, x2, y2, label in boxes:
                color = (0, 255, 255) if label.startswith("cat") else (0, 255, 0)  # yellow = not sure who
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img, label, (x1, max(y1 - 8, 25)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
            latest = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            stats["frames"] += 1
        except Exception as e:  # print the problem instead of silently stopping the camera
            print(f"[camera] ERROR: {e!r}", flush=True)
            time.sleep(1)


def write_frame(second, k, jpg, cat, moving):
    """Save a clean frame (no boxes, so other models can be tested on it).
    Around a moving cat: burst/<day>/<second>_<0, 1 or 2>.jpg. Otherwise photos/<day>/cat/ or no_cat/, or the cat's name."""
    when = time.localtime(second)
    day, name = time.strftime("%Y-%m-%d", when), time.strftime("%m%d_%H%M%S", when)
    f = BURST / day / f"{name}_{k}.jpg" if moving else SAVE_TO / day / (CAT or ("cat" if cat else "no_cat")) / f"{name}.jpg"
    queue_frames.add(f, jpg)
    stats["saved"] += 1


def recording_folder():
    return RUNS / time.strftime("%Y-%m-%d")


def log_detection(at, moved, found):
    """During a test recording: which picture this look used, when something last moved, when the look was done, what it saw."""
    line = json.dumps({"frame": at, "moved": moved, "done": time.time(), "boxes": found}) + "\n"
    try:
        queue_frames.add(recording_folder() / "looks.jsonl", line.encode())
    except queue.Full as e:
        print(f"[record] ERROR: {e!r}", flush=True)


def save_frames_loop():
    """PER_SECOND times a second, keep the newest frame in memory. While a cat moves, write them all, starting BEFORE seconds back.
    Otherwise write one every IDLE_EVERY seconds. Never waits for YOLO, so no frame is missed when that is slow."""
    recent = deque(maxlen=(BEFORE + 1) * PER_SECOND)  # [second, which frame of that second, jpg, was a cat seen, already written]
    last_save = last_slot = 0
    in_batch = False
    while True:
        time.sleep((int(time.time() * PER_SECOND) + 1) / PER_SECOND - time.time() + 0.001)
        try:
            slot = int(time.time() * PER_SECOND)
            if raw is None or slot == last_slot:
                continue
            last_slot = slot
            second, k = divmod(slot, PER_SECOND)
            img, at = raw
            recent.append([second, k, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])[1].tobytes(), bool(boxes), False])
            if at < record_until:
                queue_frames.add(recording_folder() / f"{int(at * 1000)}.jpg", recent[-1][2])  # the name is the time in milliseconds
            moving = not CAT and time.time() - moving_at <= AFTER
            if CAT:  # labelled session: one frame a second, only when a cat was seen
                todo = list(recent)[-1:] if boxes and k == 0 else []
            elif moving:
                todo = [f for f in recent if not f[4]]
                stats["batches"] += not in_batch
            else:
                todo = list(recent)[-1:] if time.time() - last_save >= IDLE_EVERY else []
            in_batch = moving
            if time.strftime("%Y-%m-%d") > COLLECT_UNTIL:
                continue
            for f in todo:
                write_frame(*f[:4], moving)
                f[4], last_save = True, f[0]
        except Exception as e:
            print(f"[save] ERROR: {e!r}", flush=True)
            time.sleep(1)


def name_cats_loop():
    """The name model is slow, so it has its own thread and the detector doesn't wait for it."""
    while True:
        box, cat = to_name.get()
        try:
            named.put((box, name_classifier_model.belly_score(cat)))
        except Exception as e:
            print(f"[name] ERROR: {e!r}", flush=True)
        to_name.task_done()


def follow_cats(events, img, at, found):
    """What is each cat doing, and who is it? Writes down the new events and gives the boxes with their labels.
    Don't print here: the log is on the SD card, and one print made the detector wait 5.7 seconds (29 December)."""
    names = [named.get() for _ in range(named.qsize())]
    seen, pictures = [], {}
    for box in found:
        cat = sitting_classifier_model.cut_out_cat(img, *box)
        pictures[box] = cat, sitting_classifier_model.classify_pose(cat)
        seen.append((box, pictures[box][1], next((belly for spot, belly in names if overlap(spot, box) >= SAME_SPOT), None)))
    for e in events.look(at, seen):
        send_events.publish(e)
    labels = []
    for c in [c for c in events.cats if c["seen"] == at]:
        cat, says = pictures[c["box"]]
        doing, name = max(says, key=says.get), events.name(c)
        labels.append((*c["box"], f"{name or 'cat'} {doing.replace('_', ' ')} {says[doing]:.0%}"))
        if doing != "moving" and not name and len(c["belly"]) < NAME_TRIES and not to_name.unfinished_tasks:
            to_name.put((c["box"], cat))
    return labels


def find_cats_loop():
    """Runs YOLO on the newest frame: right away when something moved, else every LOOK_EVERY seconds."""
    global boxes, moving_at
    watcher, events = MovingCatCheck(), CatEvents()
    while True:
        if raw is None:
            time.sleep(0.1)
            continue
        something_moved.wait(LOOK_EVERY)
        something_moved.clear()
        try:
            (img, at), moved = raw, moved_at
            r = cat_detector_model.find_cats(img)
            boxes = follow_cats(events, r.orig_img, at, [tuple(b) for b in r.boxes.xyxy.int().tolist()])
            stats["cats"] = len(boxes)
            stats["detects"] += 1
            if at < record_until:
                log_detection(at, moved, r.boxes.data.tolist())
            if watcher.is_moving(time.time(), r.orig_img, list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))):
                moving_at = time.time()
        except Exception as e:
            print(f"[detect] ERROR: {e!r}", flush=True)
            time.sleep(1)


def status_loop():
    """Every 5 seconds print how fast the camera runs and how many frames browsers fetched. Also tells the server that the camera works."""
    last, told = dict(stats), time.time()
    while True:
        time.sleep(5)
        cam_fps = (stats["frames"] - last["frames"]) / 5
        web_fps = (stats["served"] - last["served"]) / 5
        det_fps = (stats["detects"] - last["detects"]) / 5
        if cam_fps and det_fps and time.time() - told >= STILL_ON:
            told = time.time()
            send_events.happened("still on")
        size = len(latest) // 1024 if latest else 0
        print(f"[status] camera {cam_fps:.1f} fps | sent to browsers {web_fps:.1f} fps | "
              f"YOLO {det_fps:.1f}/s | frame {size} KB | cats seen {stats['cats']} | "
              f"saved {stats['saved']} frames, {stats['batches']} moving cats", flush=True)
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
def show_page():
    return PAGE


@app.route("/frame.jpg")
def send_frame():
    stats["served"] += 1
    return Response(latest or b"", mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/record")
def start_recording():
    """Start a test recording, then go back to the page, so a reload doesn't start another one."""
    global record_until
    if time.time() > record_until:
        record_until = time.time() + RECORD_FOR
        print(f"[record] saving every frame until {time.strftime('%H:%M:%S', time.localtime(record_until))}", flush=True)
    return redirect("/")


threading.Thread(target=camera_loop, daemon=True).start()
threading.Thread(target=find_cats_loop, daemon=True).start()
threading.Thread(target=name_cats_loop, daemon=True).start()
threading.Thread(target=save_frames_loop, daemon=True).start()
queue_frames.start()
pretend_feeder.start()
send_events.start()
send_events.happened("camera started")
threading.Thread(target=status_loop, daemon=True).start()
print(f"Saving {CAT} frames every second" if CAT else
      f"Saving 1 frame a second around a moving cat, else 1 every {IDLE_EVERY}s", flush=True)
print("Open http://raspberrypi.local:8000 in your browser", flush=True)
app.run(host="0.0.0.0", port=8000, threaded=True)
