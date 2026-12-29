"""Draw a box around every cat, in your browser. The labels train BOTH models (see train/prepare_training_photos.py).

    python -m server.data_curation.label_boxes.label_by_hand                # every in-focus photo, one per 20 seconds
    python -m server.data_curation.label_boxes.label_by_hand 2026-12-26     # one day
    python -m server.data_curation.label_boxes.label_by_hand --every 60     # fewer near-twins: at most one photo per 60 seconds

Then open http://raspberrypi.local:8002. The Pi draws draft boxes first (about 10 seconds per photo), you fix them:
    drag on empty space = new box      drag a box = move it      drag a corner = resize it
    click a box, then: B = Belly   M = Miso   C = cat, not sure who   X = remove the box
                       Space = sitting (bottom down, front legs straight). Not marked = not sitting
    Enter = save and go to the next    S = skip a bad photo    Left / Right = look around without saving
Box every cat with its head or at least half its body showing: an unboxed cat teaches YOLO to ignore cats.
Only a tail or a small piece showing? Press S to skip the photo. Don't box it and don't save it as empty.
No cat? Remove any wrong boxes and press Enter: empty photos are useful too.

Labels go to cat_data/boxes/<day>/<photo>.json (position 0-1 of the photo). Safe to stop and run again,
and it can run while collect_frames.py is saving photos: new ones are picked up by themselves.
"""
import argparse
import functools
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_file

from server import REPO

DATA = Path(os.environ.get("CAT_DATA", Path.home() / "Pictures" / "cat_data"))
WHO = REPO / "runs/classify/runs/belly_vs_miso/weights/best.pt"  # from train_cats.py
IN_FOCUS_FROM = "2026-12-25/1225_2003"  # collect_frames.py got autofocus here; older photos are blurry
BATCHES_FROM = "2026-12-28/1228_1418"  # collect_frames.py saves 1 frame a second around a moving cat since then: scan them all
ONE_CAT = {"cat_belly": "belly", "cat_miso": "miso"}  # folders where only that cat was in the room
SURE = 0.8  # below this a draft box is "cat", not a name (same as collect_frames.py)
MIN_SIDE = 120  # px: smaller cats are too far away to name

photos = []  # photos to label, oldest first
drafts = {}  # photo -> draft boxes, made ahead of time by draft_loop
why = {}  # photo -> why label_with_yolo.py is asking about it
app = Flask(__name__)


def label_file(photo):
    return DATA / "boxes" / photo.parent.parent.name / f"{photo.stem}.json"


def labelled():
    """(day, photo name) of every photo with a label. Much faster than asking photo by photo."""
    folder = DATA / "boxes"
    return {(d.name, f.name[:-5]) for d in (os.scandir(folder) if folder.exists() else []) if d.is_dir()
            for f in os.scandir(d) if f.name.endswith(".json")}


@functools.lru_cache(maxsize=None)
def taken(day, stem):
    return time.mktime(time.strptime(f"{day[:4]}{stem}", "%Y%m%d_%H%M%S"))


day_photos = {}  # day folder -> (when its folders last changed, its photos in order)
complete = set()  # photos that are no longer being written


def photos_of(day):
    """All photos of a day. The folder is only read again when something was added."""
    changed = sorted((d.name, d.stat().st_mtime_ns) for d in os.scandir(day) if d.is_dir())
    if day not in day_photos or day_photos[day][0] != changed:
        day_photos[day] = changed, sorted(day.glob("*/*.jpg"), key=lambda p: (p.stem, p.parent.name))
    return day_photos[day][1]


def find_photos(only_day=None, every=20):
    """One photo per `every` seconds, plus everything that's already labelled, plus every frame since BATCHES_FROM."""
    found, last, has_label = [], None, labelled()
    for day in sorted((DATA / "photos").glob(only_day or "*")):
        for p in photos_of(day):
            if not only_day and f"{day.name}/{p.stem}" < IN_FOCUS_FROM:
                continue
            if p not in complete:
                if time.time() - p.stat().st_mtime < 3:
                    continue  # may still be being written
                complete.add(p)
            t = taken(day.name, p.stem)
            if (last is None or t - last >= every or (day.name, p.stem) in has_label
                    or not only_day and f"{day.name}/{p.stem}" >= BATCHES_FROM):
                found.append(p)
                last = t
    return found


def cut_tiles(img):
    """12 overlapping 640 px pieces: far-away cats stay big enough for YOLO to find."""
    h, w = img.shape[:2]
    if h < 640 or w < 640:
        return
    for y in np.linspace(0, h - 640, 3).astype(int):
        for x in np.linspace(0, w - 640, 4).astype(int):
            yield x, y, img[y:y + 640, x:x + 640]


def is_same_cat(a, b):
    """Two boxes mostly on top of each other (or one inside the other)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    return w * h > 0.6 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def make_draft(model, who, photo):
    img = cv2.imread(str(photo))
    if img is None:
        return []
    h, w = img.shape[:2]
    found = []
    # The whole photo finds close cats, the tiles find far ones. Whole-photo boxes win: tiles can cut a cat in two.
    for x, y, part, size in [(0, 0, img, 1280)] + [(x, y, t, 640) for x, y, t in cut_tiles(img)]:
        r = model(part, classes=[15], imgsz=size, conf=0.25, verbose=False)[0].boxes  # 15 = cat
        new = sorted(zip(r.conf.tolist(), r.xyxy.int().tolist()), reverse=True)
        for _, (x1, y1, x2, y2) in new:
            box = (x1 + x, y1 + y, x2 + x, y2 + y)
            if not any(is_same_cat(box, f) for f in found):
                found.append(tuple(int(v) for v in box))
    out = []
    for x1, y1, x2, y2 in found:
        name = ONE_CAT.get(photo.parent.name, "cat")
        if name == "cat" and who and min(x2 - x1, y2 - y1) >= MIN_SIDE:
            px, py = (x2 - x1) // 10, (y2 - y1) // 10  # same 10% padding as crop_cats.py
            p = who(img[max(y1 - py, 0):y2 + py, max(x1 - px, 0):x2 + px], imgsz=224, verbose=False)[0]
            if p.probs.top1conf >= SURE:
                name = p.names[p.probs.top1].removeprefix("cat_")
        out.append({"x1": x1 / w, "y1": y1 / h, "x2": x2 / w, "y2": y2 / h, "who": name})
    return out


def load_yolo(file):
    from ultralytics import YOLO
    return YOLO(str(file))


def load_models():
    from ultralytics import YOLO
    return YOLO(str(REPO / "weights/yolo26s.pt")), YOLO(str(WHO)) if WHO.exists() else None


def draft_loop(only_day, every):
    """Look for new photos and draft boxes ahead of you."""
    global photos
    model, who = load_models()
    while True:
        try:
            photos = find_photos(only_day, every)
            todo = next((p for p in photos if p not in drafts and not label_file(p).exists()), None)
            if todo is None:
                time.sleep(5)
                continue
            drafts[todo] = make_draft(model, who, todo)
        except Exception as e:  # print it instead of silently stopping the drafts
            print(f"[draft] ERROR: {e!r}", flush=True)
            time.sleep(5)


def get_photo(day, stem):
    for p in photos:
        if p.stem == stem and p.parent.parent.name == day:
            return p
    abort(404)


@app.route("/")
def show_page():
    return PAGE


@app.route("/list")
def list_photos():
    has_label, rows = labelled(), []
    for p in photos:
        day = p.parent.parent.name
        done = (day, p.stem) in has_label
        rows.append({"day": day, "name": p.stem, "folder": p.parent.name, "done": done, "ready": done or p in drafts,
                     "why": why.get(p)})
    return jsonify(rows)


@app.route("/img/<day>/<stem>")
def send_photo(day, stem):
    return send_file(get_photo(day, stem))


@app.route("/boxes/<day>/<stem>")
def get_boxes(day, stem):
    p = get_photo(day, stem)
    if label_file(p).exists():
        return jsonify(json.loads(label_file(p).read_text()))
    return jsonify(boxes=drafts.get(p, []), skip=False)


def check_boxes(given):
    boxes = []
    for b in given:
        x1, x2 = sorted(min(max(float(b[k]), 0), 1) for k in ("x1", "x2"))
        y1, y2 = sorted(min(max(float(b[k]), 0), 1) for k in ("y1", "y2"))
        if b["who"] not in ("belly", "miso", "cat"):
            abort(400)
        box = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "who": b["who"]}
        if isinstance(b.get("sit"), bool):  # missing = nobody looked at it, so it is not used to learn sitting
            box["sit"] = b["sit"]
        boxes.append(box)
    return boxes


def write_label(p, boxes, skip):
    f = label_file(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"photo": str(p.relative_to(DATA)), "skip": skip, "boxes": boxes}))
    tmp.replace(f)  # never leaves a half-written label behind


@app.route("/save/<day>/<stem>", methods=["POST"])
def save_label(day, stem):
    data = request.get_json()
    write_label(get_photo(day, stem), check_boxes(data["boxes"]), bool(data["skip"]))
    return "ok"


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Box cats</title>
<style>
body{background:#222;color:#eee;font:16px sans-serif;margin:0;padding:8px;text-align:center}
canvas{max-width:100%;max-height:82vh;cursor:crosshair;background:#000;touch-action:none}
button{font-size:16px;margin:4px;padding:8px 14px;border-radius:8px;border:0;cursor:pointer}
#info{margin:4px}
.saving{font-size:22px;color:#5d5}.saving::after{content:"...";display:inline-block;overflow:hidden;vertical-align:bottom;animation:dots 1s steps(4) infinite}
@keyframes dots{from{width:0}to{width:1.2em}}
</style></head><body>
<div id="info">loading...</div><div><a href="grid" style="color:#5d5">4x4: many questions at once</a></div><canvas id="c"></canvas>
<div>
<button data-k="b" style="background:#f80">B = Belly</button><button data-k="m" style="background:#4cf">M = Miso</button>
<button data-k="c" style="background:#ff0">C = not sure</button><button data-k=" " style="background:#f6f">Space = sitting / not sitting</button><button data-k="x">X = delete box</button>
<button data-k="arrowleft">&larr;</button><button data-k="arrowright">&rarr;</button>
<button data-k="s">S = skip photo</button><button data-k="enter" style="background:#5d5">Enter = save + next</button>
</div>
<script>
const cv = document.getElementById("c"), g = cv.getContext("2d"), info = document.getElementById("info");
const COLOR = {belly: "#f80", miso: "#4cf", cat: "#ff0"};
let list = [], cur = null, boxes = [], sel = -1, drag = null, pic = null, busy = false, dirty = false;
const same = (a, b) => a && b && a.day === b.day && a.name === b.name;
const url = (kind, p) => `${kind}/${p.day}/${p.name}`;

async function refresh() { list = await (await fetch("list")).json(); }
function status(extra) {
  const i = list.findIndex(p => same(p, cur)), done = list.filter(p => p.done).length;
  info.className = "";
  info.textContent = (cur ? `photo ${i + 1} of ${list.length} | ${cur.day}/${cur.folder}/${cur.name} | ` : "") +
    `${done} labelled, ${list.filter(p => p.ready && !p.done).length} ready` + (extra ? " | " + extra : "");
}
async function show(p) {
  const im = new Image(); im.src = url("img", p);
  const [d] = await Promise.all([fetch(url("boxes", p)).then(r => r.json()), im.decode()]);
  cur = p; pic = im; boxes = d.boxes; sel = boxes.length ? 0 : -1; drag = null; dirty = false;
  cv.width = im.naturalWidth; cv.height = im.naturalHeight; draw();
  status(p.done ? (d.skip ? "SKIPPED before" : "already labelled") : p.why ? "QUESTION: " + p.why : "draft boxes, please check");
}
async function nextTodo() {
  await refresh();
  const p = list.find(p => p.ready && !p.done);
  if (p) return show(p);
  cur = null; pic = null; boxes = []; sel = -1; g.clearRect(0, 0, cv.width, cv.height);
  status(list.some(p => !p.done) ? "drafting boxes, please wait..." : "all done, waiting for new photos");
}
function draw() {
  if (!pic) return;
  g.drawImage(pic, 0, 0);
  boxes.forEach((b, i) => {
    const x = b.x1 * cv.width, y = b.y1 * cv.height, w = (b.x2 - b.x1) * cv.width, h = (b.y2 - b.y1) * cv.height;
    g.strokeStyle = g.fillStyle = COLOR[b.who]; g.lineWidth = i === sel ? 8 : 4; g.strokeRect(x, y, w, h);
    g.font = "bold 40px sans-serif"; g.fillText((b.who === "cat" ? "cat ?" : b.who) + (b.sit ? " SITTING" : ""), x, y > 50 ? y - 12 : y + h + 40);
    if (i === sel) for (const [cx, cy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) g.fillRect(cx - 10, cy - 10, 20, 20);
  });
}
function at(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; }
const clamp = v => Math.min(1, Math.max(0, v));
cv.onpointerdown = e => {
  if (!pic || busy) return;
  cv.setPointerCapture(e.pointerId);
  const [x, y] = at(e), r = cv.getBoundingClientRect(), near = (a, b, size) => Math.abs(a - b) * size < 12;
  if (sel >= 0) {  // corner of the chosen box: resize
    const b = boxes[sel];
    for (const kx of ["x1", "x2"]) for (const ky of ["y1", "y2"])
      if (near(b[kx], x, r.width) && near(b[ky], y, r.height)) { drag = {type: "size", kx, ky}; return; }
  }
  const inside = boxes.map((b, i) => i).filter(i => x >= boxes[i].x1 && x <= boxes[i].x2 && y >= boxes[i].y1 && y <= boxes[i].y2)
    .sort((i, j) => (boxes[i].x2 - boxes[i].x1) * (boxes[i].y2 - boxes[i].y1) - (boxes[j].x2 - boxes[j].x1) * (boxes[j].y2 - boxes[j].y1));
  if (inside.length && !e.shiftKey) { sel = inside[0]; drag = {type: "move", x, y, from: {...boxes[sel]}}; }
  else {
    const only = {cat_belly: "belly", cat_miso: "miso"}[cur.folder] || "cat";
    boxes.push({x1: x, y1: y, x2: x, y2: y, who: only}); sel = boxes.length - 1; drag = {type: "size", kx: "x2", ky: "y2", fresh: true};
  }
  draw();
};
cv.onpointermove = e => {
  if (!drag) return;
  const [x, y] = at(e), b = boxes[sel]; dirty = true;
  if (drag.type === "size") { b[drag.kx] = clamp(x); b[drag.ky] = clamp(y); }
  else {
    const f = drag.from, dx = Math.min(1 - f.x2, Math.max(-f.x1, x - drag.x)), dy = Math.min(1 - f.y2, Math.max(-f.y1, y - drag.y));
    b.x1 = f.x1 + dx; b.x2 = f.x2 + dx; b.y1 = f.y1 + dy; b.y2 = f.y2 + dy;
  }
  draw();
};
cv.onpointerup = cv.onpointercancel = () => {
  if (!drag) return;
  const b = boxes[sel];
  [b.x1, b.x2] = [Math.min(b.x1, b.x2), Math.max(b.x1, b.x2)]; [b.y1, b.y2] = [Math.min(b.y1, b.y2), Math.max(b.y1, b.y2)];
  if ((b.x2 - b.x1) * cv.width < 10 || (b.y2 - b.y1) * cv.height < 10) { boxes.splice(sel, 1); sel = -1; }  // just a click
  drag = null; draw();
};
async function key(k) {
  if (busy || drag) return;
  busy = true;
  try {
    const name = {b: "belly", m: "miso", c: "cat"}[k];
    if (name && sel >= 0) { boxes[sel].who = name; dirty = true; draw(); }
    else if (k === " " && sel >= 0) { boxes[sel].sit = !boxes[sel].sit; dirty = true; draw(); }
    else if ((k === "x" || k === "delete" || k === "backspace") && sel >= 0) { boxes.splice(sel, 1); sel = boxes.length - 1; dirty = true; draw(); }
    else if (k === "enter" && boxes.length > 2) status("NOT SAVED: only 2 cats, delete the extra box first");
    else if ((k === "enter" || k === "s") && cur) {
      info.textContent = "Saving"; info.className = "saving";
      const r = await fetch(url("save", cur), {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({boxes: boxes.map(b => ({...b, sit: !!b.sit})), skip: k === "s"})});
      if (!r.ok) throw new Error("save failed: HTTP " + r.status);
      await nextTodo();
    } else if (k === "arrowleft" || k === "arrowright") {
      if (dirty && !confirm("Leave without saving your changes?")) return;
      await refresh();
      const ok = list.filter(p => p.ready), i = ok.findIndex(p => same(p, cur));
      const p = k === "arrowleft" ? ok[i < 0 ? ok.length - 1 : i - 1] : ok[i + 1];
      if (p) await show(p);
    }
  } catch (e) { status("ERROR: " + e.message); } finally { busy = false; }
}
document.onkeydown = e => {
  const k = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) return;
  if (["b", "m", "c", "s", "x", " ", "delete", "backspace", "enter", "arrowleft", "arrowright"].includes(k)) { e.preventDefault(); if (!e.repeat) key(k); }
};
document.querySelectorAll("button").forEach(b => b.onclick = () => { b.blur(); key(b.dataset.k); });
nextTodo().catch(e => status("ERROR: " + e.message));
setInterval(async () => { if (!cur && !busy) { busy = true; try { await nextTodo(); } catch (e) {} finally { busy = false; } } }, 3000);
</script></body></html>"""

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("day", nargs="?")
    args.add_argument("--every", type=int, default=20, help="seconds between photos")
    args = args.parse_args()
    photos = find_photos(args.day, args.every)
    print(f"{len(photos)} photos, {sum(label_file(p).exists() for p in photos)} already labelled")
    threading.Thread(target=draft_loop, args=(args.day, args.every), daemon=True).start()
    print("Open http://raspberrypi.local:8002 (Ctrl+C to stop)", flush=True)
    app.run(host="0.0.0.0", port=8002, threaded=True)
