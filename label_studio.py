"""Label photos with Label Studio on your Mac. The photos stay on the Pi.

    uv run label_studio.py                # every in-focus photo, one per 20 seconds
    uv run label_studio.py 2026-12-26     # one day
    uv run label_studio.py --every 60     # fewer near-twins

1. Draws draft boxes on photos that haven't been handed out yet (about 10 seconds each) and writes them to a batch file.
2. Serves the photos and batch files on http://<pi>:8003. That page explains the rest, and it's also where the
   finished labels are uploaded. Keep this running while you label: Label Studio loads each photo from here.

Uploaded labels go to cat_data/boxes/, the same place as box_cats.py. Next: uv run make_box_dataset.py
"""
import argparse
import json
import socket
import time
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
from flask import Flask, abort, request, send_from_directory

from box_cats import DATA, find_photos, label_file, load_models, make_draft

PORT = 8003
OUT = DATA / "label_studio"  # batch files
NAMES = {"belly": "Belly", "miso": "Miso", "cat": "Cat (not sure)"}
CONFIG = """<View>
  <RectangleLabels name="label" toName="image" canRotate="false">
    <Label value="Belly" background="orange" hotkey="b"/>
    <Label value="Miso" background="deepskyblue" hotkey="m"/>
    <Label value="Cat (not sure)" background="yellow" hotkey="c"/>
  </RectangleLabels>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
</View>"""
app = Flask(__name__)


def my_ip():
    """The Pi's address on the home network (nothing is actually sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.168.1.1", 1))
        return s.getsockname()[0]


def make_batch(only_day, every, host):
    handed_out = {t["data"]["photo"] for f in OUT.glob("batch_*.json") for t in json.loads(f.read_text())}
    todo = [p for p in find_photos(only_day, every)
            if str(p.relative_to(DATA)) not in handed_out and not label_file(p).exists()]
    if not todo:
        print("No new photos to draft.")
        return
    print(f"Drafting boxes on {len(todo)} photos, about {len(todo) * 10 // 60 + 1} minutes...", flush=True)
    model, who = load_models()
    tasks = []
    for n, p in enumerate(todo, 1):
        img = cv2.imread(str(p))
        if img is None:
            print(f"Can't read {p}, left out")
            continue
        h, w = img.shape[:2]
        name = str(p.relative_to(DATA))
        result = [{"id": f"b{i}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                   "original_width": w, "original_height": h, "image_rotation": 0,
                   "value": {"x": b["x1"] * 100, "y": b["y1"] * 100, "width": (b["x2"] - b["x1"]) * 100,
                             "height": (b["y2"] - b["y1"]) * 100, "rotation": 0, "rectanglelabels": [NAMES[b["who"]]]}}
                  for i, b in enumerate(make_draft(model, who, p))]
        tasks.append({"data": {"image": f"http://{host}:{PORT}/{name}", "photo": name},
                      "predictions": [{"model_version": "draft", "result": result}]})
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / time.strftime("batch_%Y%m%d_%H%M%S.json")
    f.write_text(json.dumps(tasks))
    print(f"Made {f.name}")


def read_labels(tasks):
    """Label Studio export (the "JSON" format) -> cat_data/boxes/. Returns how many photos were saved."""
    who = {v: k for k, v in NAMES.items()}
    ready = []  # check everything first, so a bad file changes nothing
    for t in tasks:
        photo = t["data"].get("photo") or unquote(urlparse(t["data"]["image"]).path).lstrip("/")
        p = (DATA / photo).resolve()
        if not p.is_relative_to((DATA / "photos").resolve()) or not p.exists():
            raise ValueError(f"unknown photo {photo}")
        if not t.get("annotations"):
            continue  # not labelled yet
        a = max(t["annotations"], key=lambda a: a.get("updated_at") or "")  # newest version
        boxes = []
        for r in a["result"]:
            if r["type"] != "rectanglelabels":
                continue
            v = r["value"]
            names = v.get("rectanglelabels") or ["Cat (not sure)"]
            box = {"x1": v["x"], "y1": v["y"], "x2": v["x"] + v["width"], "y2": v["y"] + v["height"]}
            boxes.append({k: min(max(n / 100, 0), 1) for k, n in box.items()} | {"who": who[names[0]]})
        ready.append((p, {"photo": photo, "skip": bool(a.get("was_cancelled")), "boxes": boxes}))
    for p, label in ready:
        f = label_file(p)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(label))
    return len(ready)


@app.after_request
def allow_label_studio(r):
    r.headers["Access-Control-Allow-Origin"] = "*"  # Label Studio is on another address (the Mac)
    return r


@app.route("/photos/<path:name>")
def photo(name):
    if not name.endswith(".jpg"):
        abort(404)
    return send_from_directory(DATA / "photos", name)


@app.route("/batch/<name>")
def batch(name):
    return send_from_directory(OUT, name, as_attachment=True)


@app.route("/", methods=["GET", "POST"])
def page():
    msg = ""
    if request.method == "POST":
        try:
            n = read_labels(json.load(request.files["labels"]))
            msg = f"<p style='color:#5d5'><b>Saved labels for {n} photos.</b> Next on the Pi: uv run make_box_dataset.py</p>"
        except Exception as e:
            msg = f"<p style='color:#f66'><b>Nothing saved:</b> {escape(repr(e))}. Was it exported as JSON (not JSON-MIN)?</p>"
    files = "".join(f"<li><a href='/batch/{f.name}'>{f.name}</a> ({len(json.loads(f.read_text()))} photos)</li>"
                    for f in sorted(OUT.glob("batch_*.json"), reverse=True)) or "<li>none yet: collect photos first</li>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Cat labels</title></head>
<body style="background:#222;color:#eee;font:16px sans-serif;max-width:800px;margin:auto;padding:16px">{msg}
<h3>1. Setup, first time only</h3>
In Label Studio: Create Project, then Labeling Setup, Custom template, Code. Replace everything there with this:
<pre style="background:#000;padding:8px;user-select:all">{escape(CONFIG)}</pre>
<h3>2. Download a batch, then Import it into the project</h3><ul>{files}</ul>
Each batch only has new photos, so import each one once.
<h3>3. Label, then Export as "JSON" and upload it here</h3>
<form method="post" enctype="multipart/form-data"><input type="file" name="labels" accept=".json" required> <button>Upload labels</button></form>
<p>Uploading again later is fine: the newest version of each photo wins.</p></body></html>"""


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("day", nargs="?")
    args.add_argument("--every", type=int, default=20, help="seconds between photos")
    args.add_argument("--host", default=None, help="the Pi's address, if the guess is wrong")
    args = args.parse_args()
    host = args.host or my_ip()
    make_batch(args.day, args.every, host)
    print(f"Open http://{host}:{PORT} on your Mac (Ctrl+C to stop, but keep it running while you label)", flush=True)
    app.run(host="0.0.0.0", port=PORT, threaded=True)
