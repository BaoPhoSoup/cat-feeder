"""Sort the cat_both / cat crops by hand in your browser, one key per crop.
At the start it asks: only the cat crops, or the cat crops AND the no_cat photos.

    uv run sort_cats.py              # every day that still has unsorted crops / photos
    uv run sort_cats.py 2026-12-20   # one day

Then open http://raspberrypi.local:8001 and press:
    Cat crops:      B = Belly    M = Miso    J = junk (not a cat, blurry)    Enter = take the model's guess
    no_cat photos:  B = Belly    M = Miso    N = no cat   (the detector missed any cat you see here)
    Both:           U = undo the last one    S = skip for now
Crops go to crops/<day>/cat_belly, cat_miso or junk as hard links (no extra disk space),
and stay in cat_both / cat so crop_cats.py won't cut them again (same as presort.py).
no_cat photos go to photos/<day>/missed_belly, missed_miso or empty, also as hard links.
They are whole photos, not crops, so they don't go into training: they are the cats the detector misses.
Anything already sorted is skipped, so it's safe to stop and run again.
Stop with Ctrl+C. Next: uv run make_dataset.py, then uv run train_cats.py
"""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, send_file

DATA = Path.home() / "Pictures" / "cat_data"
WHO = Path(__file__).parent / "runs/classify/runs/belly_vs_miso/weights/best.pt"  # from train_cats.py
UNSORTED = ["cat_both", "cat"]
DONE_IN = ["cat_belly", "cat_miso", "junk", "check_belly", "check_miso", "check_unsure"]
# key -> [button text, folder]; one set for cat crops, one for no_cat photos
KEYS = {"crop": {"b": ["Belly", "cat_belly"], "m": ["Miso", "cat_miso"], "j": ["junk", "junk"]},
        "photo": {"b": ["Belly", "missed_belly"], "m": ["Miso", "missed_miso"], "n": ["no cat", "empty"]}}

answer = ""
while answer not in ("1", "2"):
    answer = input("Sort what?\n  1 = only cat pictures\n  2 = cat pictures AND no_cat pictures\n> ").strip()


def days_in(top):
    return [DATA / top / sys.argv[1]] if len(sys.argv) > 1 else sorted((DATA / top).iterdir())


todo = []  # (file, "crop" or "photo")
for day in days_in("crops"):
    done = {f.name for d in DONE_IN for f in (day / d).glob("*.jpg")}
    todo += [(f, "crop") for u in UNSORTED for f in sorted((day / u).glob("*.jpg")) if f.name not in done]
crops = len(todo)
if answer == "2":
    for day in days_in("photos"):
        done = {f.name for k in KEYS["photo"].values() for f in (day / k[1]).glob("*.jpg")}
        todo += [(f, "photo") for f in sorted((day / "no_cat").glob("*.jpg")) if f.name not in done]
print(f"{crops} crops" + (f" + {len(todo) - crops} no_cat photos" if answer == "2" else "") + " to sort")

who = None
if WHO.exists():
    from ultralytics import YOLO
    who = YOLO(str(WHO))

pos = 0
history = []  # links made, newest last, for undo
app = Flask(__name__)


def guess(f):
    if who is None:
        return None, 0
    r = who(str(f), imgsz=224, verbose=False)[0]
    return r.names[r.probs.top1], round(r.probs.top1conf.item() * 100)


@app.route("/")
def page():
    return PAGE


@app.route("/next")
def next_crop():
    if pos >= len(todo):
        return jsonify(done=True, sorted=len(history), total=len(todo))
    f, kind = todo[pos]
    name, conf = guess(f) if kind == "crop" else (None, 0)  # the model only knows crops, not whole photos
    return jsonify(done=False, n=pos + 1, total=len(todo), file=f"{f.parent.parent.name}/{f.parent.name}/{f.name}",
                   guess=name, conf=conf, keys={k: v[0] for k, v in KEYS[kind].items()})


@app.route("/img/<int:n>")
def img(n):
    return send_file(todo[n - 1][0])


@app.route("/put/<key>", methods=["POST"])
def put(key):
    global pos
    if pos < len(todo) and key in KEYS[todo[pos][1]]:
        f, kind = todo[pos]
        out = f.parent.parent / KEYS[kind][key][1]
        out.mkdir(exist_ok=True)
        if not (out / f.name).exists():
            os.link(f, out / f.name)
        history.append(out / f.name)
        pos += 1
    return "ok"


@app.route("/skip", methods=["POST"])
def skip():
    global pos
    if pos < len(todo):
        history.append(None)
        pos += 1
    return "ok"


@app.route("/undo", methods=["POST"])
def undo():
    global pos
    if history:
        link = history.pop()
        if link is not None:
            link.unlink(missing_ok=True)
        pos -= 1
    return "ok"


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Sort cats</title>
<style>
body{background:#222;color:#eee;font:18px sans-serif;text-align:center;margin:0;padding:16px}
img{max-height:70vh;max-width:95vw;border:4px solid #555;border-radius:8px}
.keys button{font-size:20px;margin:8px;padding:12px 20px;border-radius:8px;border:0;cursor:pointer}
#guess{font-size:22px;margin:8px;color:#9cf}
</style></head><body>
<div id="info">loading...</div><div id="guess"></div><img id="pic">
<div class="keys"><span id="sortkeys"></span>
<button onclick="go('skip')">S = skip</button>
<button onclick="go('undo')">U = undo</button>
</div>
<script>
let cur = null, busy = false;
async function load() {
  cur = await (await fetch('next')).json();
  if (cur.done) {
    document.getElementById('info').textContent = 'All done! Stop the program with Ctrl+C.';
    document.getElementById('guess').textContent = '';
    document.getElementById('pic').style.display = 'none';
    return;
  }
  document.getElementById('pic').style.display = '';
  document.getElementById('sortkeys').innerHTML = Object.entries(cur.keys).map(([k, t]) =>
    `<button onclick="go('put/${k}')">${k.toUpperCase()} = ${t}</button>`).join('');
  document.getElementById('pic').src = 'img/' + cur.n + '?' + Date.now();
  document.getElementById('info').textContent = cur.n + ' / ' + cur.total + '   ' + cur.file;
  document.getElementById('guess').textContent = cur.guess
    ? 'Model guess: ' + cur.guess.replace('cat_', '') + ' (' + cur.conf + '%)  - Enter to accept'
    : cur.file.includes('/no_cat/') ? 'No cat detected here. See one anyway?' : '';
}
async function go(path) {
  if (busy) return; busy = true;
  await fetch(path, {method: 'POST'}); await load(); busy = false;
}
document.onkeydown = e => {
  const k = e.key.toLowerCase();
  if (cur && cur.keys && k in cur.keys) go('put/' + k);
  else if (k === 's') go('skip');
  else if (k === 'u') go('undo');
  else if (k === 'enter' && cur && cur.guess) go('put/' + {cat_belly: 'b', cat_miso: 'm'}[cur.guess]);
};
load();
</script></body></html>"""

print("Open http://raspberrypi.local:8001 (Ctrl+C to stop)")
app.run(host="0.0.0.0", port=8001, threaded=False)
