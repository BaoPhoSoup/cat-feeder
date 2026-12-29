"""Sort crops by hand in your browser, one key per crop:
first the ones presort.py guessed (check_belly, check_miso, check_unsure), then any cat_both / cat
crops nobody has guessed yet.

    uv run old/sort_cats.py              # every day that still has unsorted crops
    uv run old/sort_cats.py 2026-12-20   # one day

Then open http://raspberrypi.local:8001 and press:
    B = Belly    M = Miso    J = junk (not a cat, blurry)    Enter = take the model's guess
    U = undo the last one    S = skip for now
Crops go to crops/<day>/cat_belly, cat_miso or junk. A check_ crop is moved out of its check_ folder;
a cat_both / cat crop is hard-linked (no extra disk space) and stays put so crop_cats.py won't cut it again.
A crop already in cat_belly, cat_miso or junk is skipped, so it's safe to stop and run again.
No need for presort.py --done afterwards (it only moves what's left in check_belly / check_miso).
Stop with Ctrl+C. Next: uv run old/make_dataset.py, then uv run old/train_cats.py
"""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, send_file

DATA = Path.home() / "Pictures" / "cat_data"
WHO = Path(__file__).parents[1] / "runs/classify/runs/belly_vs_miso/weights/best.pt"  # from train_cats.py
CHECK = ["check_belly", "check_miso", "check_unsure"]  # presort.py's guesses: sorted first
UNSORTED = ["cat_both", "cat"]
DONE_IN = ["cat_belly", "cat_miso", "junk"]
KEYS = {"b": "cat_belly", "m": "cat_miso", "j": "junk"}

days = [DATA / "crops" / sys.argv[1]] if len(sys.argv) > 1 else sorted((DATA / "crops").iterdir())
todo = []
for day in days:
    done = {f.name for d in DONE_IN for f in (day / d).glob("*.jpg")}
    for folder in CHECK + UNSORTED:
        todo += [f for f in sorted((day / folder).glob("*.jpg")) if f.name not in done]
        done |= {f.name for f in (day / folder).glob("*.jpg")}  # a guessed crop is also still in cat_both / cat
print(f"{len(todo)} crops to sort")

who = None
if WHO.exists():
    from ultralytics import YOLO
    who = YOLO(str(WHO))

pos = 0
history = []  # (where the crop went, where it came from if moved), newest last, for undo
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
    f = todo[pos]
    name, conf = guess(f)
    return jsonify(done=False, n=pos + 1, total=len(todo), file=f"{f.parent.parent.name}/{f.parent.name}/{f.name}",
                   guess=name, conf=conf)


@app.route("/img/<int:n>")
def img(n):
    return send_file(todo[n - 1])


@app.route("/put/<folder>", methods=["POST"])
def put(folder):
    global pos
    if pos < len(todo) and folder in KEYS.values():
        f = todo[pos]
        out = f.parent.parent / folder
        out.mkdir(exist_ok=True)
        moved = None
        if f.parent.name in CHECK:
            f.rename(out / f.name)  # take it out of check_: it's been looked at
            moved = f
        elif not (out / f.name).exists():
            os.link(f, out / f.name)
        history.append((out / f.name, moved))
        pos += 1
    return "ok"


@app.route("/skip", methods=["POST"])
def skip():
    global pos
    if pos < len(todo):
        history.append((None, None))
        pos += 1
    return "ok"


@app.route("/undo", methods=["POST"])
def undo():
    global pos
    if history:
        went, moved = history.pop()
        if moved is not None:
            went.rename(moved)  # back into its check_ folder
        elif went is not None:
            went.unlink(missing_ok=True)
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
<div class="keys">
<button onclick="go('put/cat_belly')">B = Belly</button>
<button onclick="go('put/cat_miso')">M = Miso</button>
<button onclick="go('put/junk')">J = junk</button>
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
  document.getElementById('pic').src = 'img/' + cur.n + '?' + Date.now();
  document.getElementById('info').textContent = cur.n + ' / ' + cur.total + '   ' + cur.file;
  document.getElementById('guess').textContent = cur.guess
    ? 'Model guess: ' + cur.guess.replace('cat_', '') + ' (' + cur.conf + '%)  - Enter to accept' : '';
}
async function go(path) {
  if (busy) return; busy = true;
  await fetch(path, {method: 'POST'}); await load(); busy = false;
}
document.onkeydown = e => {
  const k = e.key.toLowerCase();
  if (k === 'b') go('put/cat_belly');
  else if (k === 'm') go('put/cat_miso');
  else if (k === 'j') go('put/junk');
  else if (k === 's') go('skip');
  else if (k === 'u') go('undo');
  else if (k === 'enter' && cur && cur.guess) go('put/' + cur.guess);
};
load();
</script></body></html>"""

print("Open http://raspberrypi.local:8001 (Ctrl+C to stop)")
app.run(host="0.0.0.0", port=8001, threaded=False)
