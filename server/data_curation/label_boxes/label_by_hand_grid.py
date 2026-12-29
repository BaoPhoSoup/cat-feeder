"""The 4x4 page (/grid): 16 "is this box right?" questions at once, in the order the photos were taken.

label_with_yolo.py adds it to the label page. Questions where you may have to find a cat yourself stay on the normal page.
"""
import bisect
import re

import cv2
from flask import Response, abort, jsonify, request

GRID_WHY = ("is this a cat?", "only 2 cats", "is it still there?")  # questions that are about the boxes themselves
NEAR = 4  # frames to play before and after
NEAR_TIME = 25  # seconds: further away isn't the same moment


def add_grid_page(al):
    bc = al.bc

    def zoom_on(boxes):
        """Left, top and size (0-1) of a piece with all boxes in it and some room around them."""
        x1, y1 = min(b["x1"] for b in boxes), min(b["y1"] for b in boxes)
        x2, y2 = max(b["x2"] for b in boxes), max(b["y2"] for b in boxes)
        s = min(max((x2 - x1) * 1.5, (y2 - y1) * 1.5, 0.3), 1)
        return [round(min(max((a + b) / 2 - s / 2, 0), 1 - s), 4) for a, b in ((x1, x2), (y1, y2))] + [round(s, 4)]

    def maybe_more(p, boxes):
        """A weak hint of a cat outside the boxes: you need the whole photo for that one."""
        w, h = al.scans[p]["size"]
        px = [[b["x1"] * w, b["y1"] * h, b["x2"] * w, b["y2"] * h] for b in boxes]
        return any(all(al.overlap(hint, b) < 0.3 and not bc.is_same_cat(hint, b) for b in px) for hint in al.scans[p]["hints"])

    def frames_near(p):
        photos = bc.photos_of(p.parent.parent)
        i, t = bisect.bisect_left(photos, p.stem, key=lambda q: q.stem), al.time_of(p)
        return [[q.stem, round(al.time_of(q) - t)] for q in photos[max(i - NEAR, 0):i + NEAR + 1] if abs(al.time_of(q) - t) <= NEAR_TIME]

    @bc.app.route("/grid")
    def grid_page():
        return PAGE

    @bc.app.route("/boxes/grid")
    def grid_questions():
        with al.lock:
            rows, other = [], 0
            for p in sorted(bc.why, key=al.time_of):
                boxes = bc.drafts.get(p)
                if boxes and any(w in bc.why[p] for w in GRID_WHY) and not maybe_more(p, boxes):
                    rows.append({"day": p.parent.parent.name, "name": p.stem, "boxes": boxes, "zoom": zoom_on(boxes),
                                 "near": frames_near(p)})
                else:
                    other += 1
        return jsonify(rows=rows, other=other)

    @bc.app.route("/crop/<day>/<stem>")
    def crop(day, stem):
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", day) or not re.fullmatch(r"\d{4}_\d{6}", stem):
            abort(404)
        f = next((bc.DATA / "photos" / day).glob(f"*/{stem}.jpg"), None)
        img = cv2.imread(str(f)) if f else None
        if img is None:
            abort(404)
        h, w = img.shape[:2]
        x, y, s = (min(max(request.args.get(k, d, float), 0), 1) for k, d in (("x", 0), ("y", 0), ("s", 1)))
        img = img[int(y * h):max(int((y + s) * h), int(y * h) + 2), int(x * w):max(int((x + s) * w), int(x * w) + 2)]
        img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), mimetype="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})

    @bc.app.route("/save/grid", methods=["POST"])
    def save_grid():
        known = {(p.parent.parent.name, p.stem): p for p in list(al.scans)}
        todo = [(known.get((d["day"], d["name"])), bc.check_boxes(d["boxes"])) for d in request.get_json()]
        if any(p is None for p, _ in todo):
            abort(404)
        for p, boxes in todo:
            bc.write_label(p, boxes, False)
        return jsonify(saved=len(todo))


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cats 4x4</title><style>
*{box-sizing:border-box}
body{background:#222;color:#eee;font:16px sans-serif;margin:0;padding:6px;text-align:center;user-select:none;-webkit-user-select:none}
button,a.b{font:16px sans-serif;margin:2px;padding:8px 14px;border-radius:8px;border:3px solid transparent;cursor:pointer;color:#000;background:#ccc;text-decoration:none;display:inline-block}
button.on{border-color:#fff;box-shadow:0 0 0 2px #000 inset}
#info{margin:4px;min-height:20px}
#grid{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin:auto;width:min(100%,calc((100vh - 122px)*16/9))}
.t{position:relative;aspect-ratio:16/9;background:#000 center/cover;overflow:hidden;cursor:pointer}
.t img{width:100%;height:100%;display:block;pointer-events:none}
.t .w{position:absolute;left:3px;bottom:3px;background:#000b;padding:1px 6px;font-size:13px;pointer-events:none}
.x{position:absolute;border:3px solid;cursor:pointer}
.x b{position:absolute;left:-3px;bottom:100%;font-size:13px;line-height:17px;padding:0 5px;color:#000;white-space:nowrap}
.x.top b{bottom:auto;top:0;left:0}
.x.no{border:3px dashed #f33;background:linear-gradient(to top right,#0000 47%,#f33 47% 53%,#0000 53%)}
.play .x{opacity:.25}
.later img{opacity:.25}.later .x{display:none}
.later::after{content:"later";position:absolute;inset:0;display:grid;place-items:center;font-size:26px;pointer-events:none}
.saving{font-size:22px;color:#5d5}.saving::after{content:"...";display:inline-block;overflow:hidden;vertical-align:bottom;animation:dots 1s steps(4) infinite}
@keyframes dots{from{width:0}to{width:1.2em}}
@media(max-width:700px){#grid{grid-template-columns:repeat(2,1fr);width:100%}}
</style></head><body>
<div><button data-k="x" style="background:#f66">X = not a cat</button><button data-k="c" style="background:#ff0">C = cat</button>
<button data-k="b" style="background:#f80">B = Belly</button><button data-k="m" style="background:#4cf">M = Miso</button>
<button data-k="enter" style="background:#5d5">Enter = save all + next</button>
<a class="b" href="./">One by one</a></div>
<div id="info">loading...</div><div id="grid"></div>
<script>
const $ = id => document.getElementById(id), COLOR = {belly: "#f80", miso: "#4cf", cat: "#ff0"}, NAME = {belly: "Belly", miso: "Miso", cat: "cat"};
let queue = [], batch = [], other = 0, brush = "x", shown = 0, note = "", saving = 0, timer = null;
const seen = new Set();  // answered, or put aside for later
const id = q => q.day + "/" + q.name;
const src = (q, name) => `crop/${q.day}/${name}?x=${q.zoom[0]}&y=${q.zoom[1]}&s=${q.zoom[2]}`;
const clock = n => n.slice(5, 7) + ":" + n.slice(7, 9) + ":" + n.slice(9, 11);

function info() {
  $("info").className = saving ? "saving" : "";
  $("info").textContent = saving ? "Saving" : batch.length
    ? `Click the boxes that are wrong. Missing a box? Click the photo = later. | ${batch.length + queue.length} left${note && " | " + note}`
    : `Nothing left here. ${other} questions need the "One by one" page.`;
  document.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.k === brush));
}
function drawTile(q, t) {
  t.classList.toggle("later", !!q.later);
  t.querySelectorAll(".x").forEach(e => e.remove());
  const [zx, zy, zs] = q.zoom;
  const size = b => (b.x2 - b.x1) * (b.y2 - b.y1);
  [...q.boxes].sort((a, b) => size(b) - size(a)).forEach(b => {  // small ones on top, or you can't click a box inside a box
    const e = document.createElement("div"), pc = v => v / zs * 100 + "%";
    e.className = "x" + (b.no ? " no" : "") + ((b.y1 - zy) / zs < 0.09 ? " top" : "");
    Object.assign(e.style, {left: pc(b.x1 - zx), top: pc(b.y1 - zy), width: pc(b.x2 - b.x1), height: pc(b.y2 - b.y1)});
    if (!b.no) e.style.borderColor = COLOR[b.who];
    const l = document.createElement("b"); l.textContent = b.no ? "not a cat" : NAME[b.who]; l.style.background = b.no ? "#f33" : COLOR[b.who];
    e.append(l);
    e.onclick = ev => { ev.stopPropagation();
      if (brush === "x") b.no = !b.no; else { b.no = false; b.who = {c: "cat", b: "belly", m: "miso"}[brush]; }
      drawTile(q, t); };
    t.append(e);
  });
}
function stop() { clearInterval(timer); timer = null; }
function render() {
  stop(); $("grid").textContent = ""; shown = Date.now();
  for (const q of batch) {
    const t = document.createElement("div"), im = new Image(), w = document.createElement("span");
    t.className = "t"; w.className = "w"; w.textContent = clock(q.name); im.onerror = () => { q.later = true; drawTile(q, t); }; im.src = src(q, q.name); t.append(im, w);
    t.onclick = () => { q.later = !q.later; drawTile(q, t); };
    t.onmouseenter = () => {  // play the frames around it
      stop(); let i = 0; const pics = q.near.map(([n]) => { const p = new Image(); p.src = src(q, n); return p; });
      timer = setInterval(() => {
        const [n, s] = q.near[i], p = pics[i]; if (!p.complete) return;
        if (p.naturalWidth) im.src = p.src;
        t.classList.toggle("play", s !== 0); w.textContent = clock(q.name) + (s ? ` ${s > 0 ? "+" : ""}${s} s` : ""); i = (i + 1) % q.near.length;
      }, 400);
    };
    t.onmouseleave = () => { stop(); im.src = src(q, q.name); t.classList.remove("play"); w.textContent = clock(q.name); };
    drawTile(q, t); $("grid").append(t);
  }
  queue.slice(0, 16).forEach(q => { new Image().src = src(q, q.name); });  // the next ones are ready when you are
  info();
}
async function load() {
  const r = await fetch("boxes/grid"); if (!r.ok) throw new Error("HTTP " + r.status);
  const d = await r.json(), here = new Set(batch.map(id));
  other = d.other; queue = d.rows.filter(q => !seen.has(id(q)) && !here.has(id(q)));
  if (!batch.length && queue.length) { batch = queue.splice(0, 16); render(); } else info();
}
async function save() {
  if (!batch.length || Date.now() - shown < 700 || [...document.querySelectorAll(".t img")].some(i => !i.complete)) return;  // never answers unseen photos
  const many = batch.map(q => !q.later && q.boxes.filter(b => !b.no).length > 2);
  many.forEach((m, i) => { $("grid").children[i].style.outline = m ? "4px solid #f33" : ""; });
  if (many.includes(true)) { note = "NOT SAVED: more than 2 cats in the red ones. Cross out the wrong boxes."; info(); return; }
  const done = batch, send = done.filter(q => !q.later).map(q => ({day: q.day, name: q.name,
    boxes: q.boxes.filter(b => !b.no).map(({x1, y1, x2, y2, who}) => ({x1, y1, x2, y2, who}))}));
  done.forEach(q => seen.add(id(q))); batch = queue.splice(0, 16); saving++; note = ""; render();
  try {
    if (send.length) {
      const r = await fetch("save/grid", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(send)});
      if (!r.ok) throw new Error("HTTP " + r.status);
    }
  } catch (e) {
    note = `ERROR, the last ${done.length} are NOT saved (${e.message}). They come back next.`;
    done.forEach(q => seen.delete(id(q))); queue.unshift(...done); saving--; if (!batch.length) batch = queue.splice(0, 16); render(); return;
  }
  saving--;
  try { await load(); } catch (e) { note += ", can't get new questions: " + e.message; info(); }
}
function key(k) {
  if (k === "enter") save();
  else { brush = k; info(); }
}
document.onkeydown = e => { const k = e.key.toLowerCase(); if (e.ctrlKey || e.metaKey) return;
  if (["x", "c", "b", "m", "enter"].includes(k)) { e.preventDefault(); if (!e.repeat) key(k); } };
document.querySelectorAll("button").forEach(b => b.onclick = () => { b.blur(); key(b.dataset.k); });
load().catch(e => { $("info").textContent = "ERROR: " + e.message; });
setInterval(() => { if (!batch.length && !saving) load().catch(() => {}); }, 5000);
</script></body></html>"""
