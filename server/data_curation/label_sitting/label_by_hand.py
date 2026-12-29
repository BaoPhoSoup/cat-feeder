"""Pages for quick answers by hand. Label files are not touched.

    /         every sitting cat: Belly or Miso?           -> cat_data/sit/your_answers.json
    /sitting  tap the cats that sit, then Next            -> cat_data/sit/your_sitting.json

    /lying    the other cats: lying down or moving?       -> cat_data/sit/your_sitting.json

    /lying?recheck   the lying down cats again, because crouching doesn't count anymore, then the new cats without your label.
                     Also keeps which ones are done -> cat_data/sit/your_recheck.json
    /lying?look      the doubtful ones from look.json. They start empty, so nothing is saved without a tap -> cat_data/sit/your_look.json
    /sitting?check   only the cats where you and Claude disagree
    /lying?doubt and /?doubt   only the ones that need you: Claude is unsure after a second look (cat_data/sit/doubt.json),
                               or label_with_model.py couldn't decide on a new cat
    /blurry   tap on every cat in the ball session photos -> cat_data/sit/your_blurry.json

    /?more    names that help most: one tap names a whole visit of that cat (label_same_spot.py)

Qwen's suggestions are filled in already (label_with_qwen.py). They only count as yours after you press Next.
Answers become training folders, and new photos join by themselves: see label_queue.py.

    ~/venv/bin/python -m server.data_curation.label_sitting.label_by_hand     # http://<server>:8010
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request

from server.data_curation.label_sitting import label_queue, label_with_qwen

DATA = Path("/data/cat_data")
ANSWERS = DATA / "sit" / "your_answers.json"
app = Flask(__name__)
lock = threading.Lock()
changed = threading.Event()  # an answer came in: sort the folders again


SITTING = DATA / "sit" / "your_sitting.json"
MORE = DATA / "sit" / "ask_names.json"  # one picture per group of photos without a name, biggest group first
RECHECK = DATA / "sit" / "your_recheck.json"  # cat -> your answer with the new rule
LOOK = DATA / "sit" / "your_look.json"  # the same for the doubtful ones in look.json
AUTO = DATA / "sit" / "auto.json"  # new cats that were labeled without you, or "ask"
everyone = label_queue.cats()  # new cats only join at the end, so an open page keeps showing the right pictures


checked = set()
asked = set()


def to_name():
    """Sitting cats: the ones you tapped as sitting, and the ones already on the page from the first round."""
    a, s = answers(), answers(SITTING)
    s = {i: x["pose"] for i, x in answers(AUTO).items()} | s
    return [c for c in everyone if s.get(c["id"]) == "yes" or (c["id"] in a and s.get(c["id"]) not in ("no", "lying", "crouching", "moving"))]


def answers(path=ANSWERS):
    return json.loads(path.read_text()) if path.exists() else {}


@app.route("/sitting")
def sitting_page():
    return SIT


@app.route("/sitting/list")
def sitting_list():
    a, qwen = answers(SITTING), answers(label_with_qwen.SAID)
    cats = [{"id": c["id"], "pic": n, "time": c["time"][5:16], "a": a.get(c["id"]), "guess": qwen.get(c["id"])} for n, c in enumerate(everyone)]
    if "check" in request.args:  # only the cats where you and Claude disagree
        claude = {c["id"]: c.get("sit") for c in everyone}
        cats = [x for x in cats if (x["a"], claude[x["id"]]) in (("no", True), ("yes", False)) or x["id"] in checked]
        checked.update(x["id"] for x in cats)  # they stay on the page after you change an answer
    return jsonify(cats)


@app.route("/lying")
def lying_page():
    return LYING


@app.route("/lying/list")
def lying_list():
    """Cats that aren't sitting, and where Qwen and Claude don't agree. With ?all also the rest, like the ones that are mostly out of view."""
    a, qwen, claude = answers(SITTING), answers(label_with_qwen.SAID), answers(DATA / "sit/claude_pose.json")
    cats = []
    if "look" in request.args:
        redo, by = answers(LOOK), {c["id"]: n for n, c in enumerate(everyone)}
        return jsonify([{"id": i, "pic": by[i], "time": everyone[by[i]]["time"], "a": redo.get(i), "guess": None} for i in answers(DATA / "sit/look.json")["cats"]])
    if "recheck" in request.args:
        redo, old, new = answers(RECHECK), set(answers(DATA / "sit/recheck.json")["cats"]), answers(AUTO)
        for n, c in enumerate(everyone):
            i = c["id"]
            if i in old or i in redo or i in new and i not in a:  # only the old ones start with a label, the one they have now
                cats.append({"id": i, "pic": n, "time": c["time"], "a": redo.get(i), "guess": "lying" if i in old else None})
        return jsonify(sorted(cats, key=lambda x: (x["id"] not in old, x["time"])))
    asked.update(i for i, x in answers(AUTO).items() if x["pose"] == "ask" and i not in a and "doubt" in request.args)
    doubt = asked | set(answers(DATA / "sit/doubt.json").get("pose", []))
    for n, c in enumerate(everyone):
        now = label_queue.pose_of(c["id"], a, qwen, claude)
        if "doubt" in request.args:  # sitting cats too, filled in with the label they have now
            if c["id"] in doubt:
                cats.append({"id": c["id"], "pic": n, "a": now if now in ("yes", "lying", "crouching", "moving", "unsure") else None, "guess": claude.get(c["id"])})
            continue
        if c["id"] in asked or now == "no" and c["id"] in qwen and claude.get(c["id"]) != "unsure" or "all" in request.args and now in ("no", "lying", "moving"):
            if "all" not in request.args:
                asked.add(c["id"])  # it stays on the page after your answer
            mine = a.get(c["id"])
            cats.append({"id": c["id"], "pic": n, "a": None if mine == "no" else mine, "guess": claude.get(c["id"]) or qwen.get(c["id"])})
    if "doubt" in request.args:  # new cats that probably sit or lie down come first
        return jsonify(sorted(cats, key=lambda x: answers(AUTO).get(x["id"], {}).get("moving", 0)))
    return jsonify(sorted(cats, key=lambda x: x["guess"] != "lying"))  # the same kind together: a wrong one stands out


@app.route("/sitting/pic/<int:n>.jpg")
def sitting_pic(n):
    return picture(everyone[n])


@app.route("/sitting/save", methods=["POST"])
def sitting_save():
    d = request.get_json()
    if d is None or not set(d) <= {c["id"] for c in everyone} or not set(d.values()) <= {"yes", "no", "unsure", "lying", "crouching", "moving"}:
        return "unknown answer", 400
    with lock:
        a = answers(SITTING)
        a |= {i: v for i, v in d.items() if v != "no" or a.get(i) not in ("lying", "crouching", "moving")}  # "not sitting" doesn't undo those
        tmp = SITTING.with_suffix(".tmp")
        tmp.write_text(json.dumps(a, indent=1))
        tmp.replace(SITTING)
        for word, done in (("recheck", RECHECK), ("look", LOOK)):
            if word in request.args:
                tmp = done.with_suffix(".tmp")
                tmp.write_text(json.dumps(answers(done) | d, indent=1))
                tmp.replace(done)
    changed.set()
    return "ok"


@app.route("/")
def name_page():
    return PAGE


@app.route("/list")
def name_list():
    a = answers()
    if "more" in request.args:
        cats = json.loads(MORE.read_text())
        return jsonify([{"id": c["id"], "time": f"{c['time'][5:16]}, names {c['names']} photos", "a": a.get(c["id"])} for c in cats if c["names"] or a.get(c["id"])])
    if "doubt" in request.args:
        # filled in by hand: names that don't fit together
        doubt, by = answers(DATA / "sit/doubt.json"), {c["id"]: c for c in [*everyone, *json.loads(MORE.read_text())]}
        return jsonify([{"id": i, "time": f"{doubt.get('notes', {}).get(i, '')} {by[i]['time'][5:16]}", "a": a.get(i)} for i in doubt["names"] if i in by])
    left = sorted(to_name(), key=lambda c: (bool(a.get(c["id"])), c["time"]))  # the ones without a name first
    return jsonify([{"id": c["id"], "time": c["time"][5:16], "a": a.get(c["id"])} for c in left])


@app.route("/pic/<name>.jpg")
def name_pic(name):
    return picture(next((c for c in [*everyone, *json.loads(MORE.read_text())] if c["id"] == name), None) or abort(404))


@app.route("/frames/<name>.jpg")
def nearby_frames(name):
    """The same cat a bit earlier and later, 3 pictures wide."""
    c = next((c for c in json.loads(MORE.read_text()) if c["id"] == name), None) or abort(404)
    tiles = []
    for f in c.get("frames") or [c]:
        cut = cv2.imdecode(np.frombuffer(picture(f).data, np.uint8), 1)
        s = 400 / max(cut.shape[:2])
        cut = cv2.resize(cut, None, fx=s, fy=s)[:400, :400]
        tile = np.full((400, 400, 3), 230, np.uint8)
        tile[:cut.shape[0], :cut.shape[1]] = cut
        cv2.putText(tile, f["time"][11:19], (8, 390), 0, 0.8, (0, 0, 0), 5)
        cv2.putText(tile, f["time"][11:19], (8, 390), 0, 0.8, (255, 255, 255), 2)
        tiles.append(tile)
    tiles += [np.full((400, 400, 3), 255, np.uint8)] * (-len(tiles) % 3)
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
    return Response(cv2.imencode(".jpg", np.vstack(rows))[1].tobytes(), mimetype="image/jpeg")


def picture(c):
    img = cv2.imread(str(DATA / c["photo"]))
    if img is None:
        img = cv2.imread(str(next(DATA.glob("photos/*/*/" + Path(c["photo"]).name))))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h
    r = 0.7 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 255), max(2, int(r / 90)))  # which cat is meant, when there are two
    cut = img[int(max(cy - r, 0)):int(cy + r), int(max(cx - r, 0)):int(cx + r)]
    s = 480 / max(cut.shape[:2])
    return Response(cv2.imencode(".jpg", cv2.resize(cut, None, fx=s, fy=s))[1].tobytes(), mimetype="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


BLURRY = DATA / "sit" / "your_blurry.json"  # photo -> [[x, y], ...], one point on each cat, 0 to 1
blurry = json.loads((DATA / "sit/blurry_photos.json").read_text())  # which photos, in order


@app.route("/blurry")
def blurry_page():
    return BLUR


@app.route("/blurry/list")
def blurry_list():
    a, claude = answers(BLURRY), answers(DATA / "sit/claude_blurry.json").get("photos", {})
    return jsonify([{"id": p, "a": a.get(p), "claude": claude.get(p, {}).get("cats", [])} for p in blurry])


@app.route("/blurry/pic/<int:n>.jpg")
def blurry_pic(n):
    img = cv2.imread(str(DATA / blurry[n]))
    return Response(cv2.imencode(".jpg", cv2.resize(img, (1600, 900), interpolation=cv2.INTER_AREA), [1, 88])[1].tobytes(),
                    mimetype="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.route("/blurry/save", methods=["POST"])
def blurry_save():
    d = request.get_json()
    ok = d and d.get("id") in blurry and isinstance(d.get("a"), list) and all(
        len(p) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p) for p in d["a"])
    if not ok:
        return "unknown answer", 400
    with lock:
        a = answers(BLURRY) | {d["id"]: d["a"]}
        tmp = BLURRY.with_suffix(".tmp")
        tmp.write_text(json.dumps(a, indent=1))
        tmp.replace(BLURRY)
    return "ok"


@app.route("/save", methods=["POST"])
def name_save():
    d = request.get_json()
    if d.get("id") not in {c["id"] for c in [*everyone, *json.loads(MORE.read_text())]} or d.get("a") not in ("belly", "miso", "not sitting", "unsure", None):
        return "unknown answer", 400
    with lock:
        a = answers()
        a[d["id"]] = d["a"]
        tmp = ANSWERS.with_suffix(".tmp")
        tmp.write_text(json.dumps(a, indent=1))
        tmp.replace(ANSWERS)
    changed.set()
    return "ok"


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Who is sitting?</title>
<style>body{font:16px system-ui;margin:0;background:#f6f5f1;color:#222}header{position:sticky;top:0;background:#fff;padding:10px 14px;border-bottom:1px solid #ddd;z-index:1}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px;padding:12px}.c{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}
.c.done{opacity:.55}img{width:100%;aspect-ratio:1;object-fit:contain;background:#ddd;display:block}.t{padding:4px 8px;font-size:13px;color:#666}
.b{display:flex}.b button{flex:1;padding:12px 2px;border:0;border-top:1px solid #ddd;background:#fff;font:inherit;font-size:15px;cursor:pointer}.b button+button{border-left:1px solid #ddd}.b button.on{background:#2b5fb4;color:#fff}</style>
<header><b id=h>Who is sitting?</b> <span id=n></span> <span id=e style="color:#b00"></span></header><main id=m></main>
<script>
const more=location.search!="";if(more)h.textContent="Who is in the yellow box? Tap a picture to see before and after.";const pairs=location.search=="?doubt";if(pairs){h.textContent="The 2 cats of a pair are never the same cat. Tap the right name on the wrong one.";const m=document.querySelector("main");m.style.gridTemplateColumns="1fr";m.style.maxWidth="760px"}let L=[];const count=()=>n.textContent=L.filter(x=>x.a).length+" of "+L.length+" done";
fetch("/list"+location.search).then(r=>r.json()).then(l=>{L=l;count();l.forEach((x,i)=>{const d=document.createElement("div");d.className="c"+(x.a?" done":"");
d.innerHTML=`<img loading=lazy src="${pairs?`/frames/${x.id}.jpg`:`/pic/${x.id}.jpg?box`}"><div class=t>${x.time}</div><div class=b></div>`;
const g=d.firstChild;if(pairs){g.style.aspectRatio="auto";d.style.opacity=1}else if(more)g.onclick=()=>g.src=g.src.includes("/frames/")?`/pic/${x.id}.jpg?box`:`/frames/${x.id}.jpg`;
for(const [k,t] of [["belly","Belly"],["miso","Miso"],more?["unsure","Can't tell"]:["not sitting","Not sitting"]]){const b=document.createElement("button");b.textContent=t;b.className=x.a==k?"on":"";
b.onclick=async()=>{const a=x.a==k?null:k;try{const r=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:x.id,a})});if(!r.ok)throw 0;e.textContent=""}catch(_){e.textContent="Not saved, try again";return}
x.a=a;d.classList.toggle("done",!!a);d.querySelectorAll("button").forEach(q=>q.className=q===b&&a?"on":"");count()};d.querySelector(".b").append(b)}m.append(d)})})
</script>"""

SIT = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Is this cat sitting?</title>
<style>body{font:16px system-ui;margin:0;background:#f6f5f1;color:#222}header{position:sticky;top:0;background:#fff;padding:10px 14px;border-bottom:1px solid #ddd;z-index:1;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:10px 18px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer}#next{background:#2b5fb4;color:#fff;border-color:#2b5fb4}button:disabled{opacity:.4}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;padding:12px}.c{position:relative;border:4px solid transparent;border-radius:8px;overflow:hidden;background:#ddd;cursor:pointer;user-select:none}
.c img{width:100%;aspect-ratio:1;object-fit:contain;display:block}.c span{position:absolute;left:0;bottom:0;right:0;padding:4px 8px;font-size:14px;font-weight:600;color:#fff}.c.yes{border-color:#2b5fb4}.c.yes span{background:#2b5fb4}.c.unsure{border-color:#777}.c.unsure span{background:#777}</style>
<header><b>Tap every cat that sits upright: bottom down, head higher than the torso, front legs mostly straight</b><span>Tap twice = can't tell</span><button id=back>Back</button><button id=next>Next</button><span id=n></span><span id=e style="color:#b00"></span></header><main id=m></main>
<script>
const P=24,$=i=>document.getElementById(i),T={yes:"Sitting",unsure:"Can't tell",no:""},N={no:"yes",yes:"unsure",unsure:"no"};let L=[],p=0,now={};
function show(){now={};$("m").innerHTML="";L.slice(p*P,p*P+P).forEach((x,i)=>{now[x.id]=x.a in T?x.a:!x.a&&x.guess in T?x.guess:"no";const d=document.createElement("div");d.innerHTML=`<img src="/sitting/pic/${x.pic}.jpg?box"><span></span>`;
const paint=()=>{d.className="c "+now[x.id];d.lastChild.textContent=T[now[x.id]]};paint();d.onclick=()=>{now[x.id]=N[now[x.id]];paint()};$("m").append(d)});
const all=Math.ceil(L.length/P);$("n").textContent=`Page ${p+1} of ${all}, ${L.filter(x=>x.a).length} of ${L.length} cats done`;$("back").disabled=!p;$("next").textContent=p+1<all?"Next":"Finish";scrollTo(0,0);
for(let i=(p+1)*P;i<Math.min(L.length,(p+2)*P);i++)new Image().src=`/sitting/pic/${L[i].pic}.jpg?box`}
async function save(step){$("next").disabled=$("back").disabled=true;try{const r=await fetch("/sitting/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(now)});if(!r.ok)throw 0;$("e").textContent="";L.forEach(x=>{if(now[x.id])x.a=now[x.id]});
if((p+1)*P>=L.length&&step>0){$("m").innerHTML="<h2>All done, thank you!</h2>";$("n").textContent="";return}p+=step;show()}catch(_){$("e").textContent="Not saved, try again";$("back").disabled=!p}$("next").disabled=false}
$("next").onclick=()=>save(1);$("back").onclick=()=>{p--;show()};
fetch("/sitting/list"+location.search).then(r=>r.json()).then(l=>{L=l;const k=l.findIndex(x=>!x.a);p=k<0?0:Math.floor(k/P);show()})
</script>"""

LYING = SIT
for old, new in (("Is this cat sitting?", "Sitting, lying down or moving?"),
                 ("Tap every cat that sits upright: bottom down, head higher than the torso, front legs mostly straight", "Look only at the cat in the yellow box. Tap to change its label"),
                 ("Tap twice = can't tell", "Sitting = upright, front legs mostly straight. Lying down = belly on the floor. Moving = on its feet. Crouching = belly off the floor, left out"),
                 ("T={yes:\"Sitting\",unsure:\"Can't tell\",no:\"\"}", "T={lying:\"Lying down\",crouching:\"Crouching\",yes:\"Sitting\",moving:\"Moving\",unsure:\"Can't tell\",none:\"Tap to label\"}"),
                 ("N={no:\"yes\",yes:\"unsure\",unsure:\"no\"}", "N={none:\"yes\",yes:\"lying\",lying:\"moving\",moving:\"crouching\",crouching:\"unsure\",unsure:\"yes\"}"),
                 (":\"no\";const d", ":\"none\";const d"),  # not labeled: isn't saved
                 ("JSON.stringify(now)", "JSON.stringify(Object.fromEntries(Object.entries(now).filter(v=>v[1]!=\"none\")))"),
                 ("if(now[x.id])x.a", "if(now[x.id]&&now[x.id]!=\"none\")x.a"),
                 ("fetch(\"/sitting/save\"", "fetch(\"/sitting/save\"+location.search"),
                 ("minmax(170px", "minmax(230px"),
                 ("\"/sitting/list\"", "\"/lying/list\""),
                 (".c.unsure{", ".c.lying{border-color:#8a5a2b}.c.lying span{background:#8a5a2b}.c.crouching{border-color:#7e3fa8}.c.crouching span{background:#7e3fa8}.c.none span{background:#0008}.c.moving{border-color:#c2410c}.c.moving span{background:#c2410c}.c.unsure{")):
    assert LYING.count(old) == 1, old
    LYING = LYING.replace(old, new)

BLUR = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Where are the cats?</title>
<style>body{font:16px system-ui;margin:0;background:#222;color:#fff}header{padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:10px 18px;border:0;border-radius:8px;cursor:pointer}#next{background:#2b5fb4;color:#fff}button:disabled{opacity:.4}
#w{position:relative;margin:auto;width:min(100vw,calc((100vh - 70px)*16/9));cursor:crosshair}#w img{width:100%;aspect-ratio:16/9;display:block;background:#444}
#w i{position:absolute;width:34px;height:34px;margin:-20px 0 0 -20px;border:3px solid #ffb300;border-radius:50%;box-shadow:0 0 0 2px #000;cursor:pointer}</style>
<header><b>Circles = cats that Claude marked. Tap a circle to remove it, tap a missed cat to add it</b><button id=back>Back</button><button id=next>No cat, next</button><span id=n></span><span id=e style="color:#ff8a80"></span></header><div id=w><img id=g></div>
<script>
const $=i=>document.getElementById(i);let L=[],p=0,a=[],busy=false;
function dots(){document.querySelectorAll("#w i").forEach(d=>d.remove());a.forEach((q,k)=>{const d=document.createElement("i");d.style.left=q[0]*100+"%";d.style.top=q[1]*100+"%";d.onclick=ev=>{ev.stopPropagation();a.splice(k,1);dots()};$("w").append(d)});
$("next").textContent=a.length?a.length+(a.length>1?" cats":" cat")+", next":"No cat, next"}
function show(){a=(L[p].a||L[p].claude).slice();$("g").src=`/blurry/pic/${p}.jpg`;$("n").textContent=`Photo ${p+1} of ${L.length}`;$("back").disabled=!p;dots();for(let i=p+1;i<Math.min(L.length,p+4);i++)new Image().src=`/blurry/pic/${i}.jpg`}
$("w").onclick=ev=>{const r=$("w").getBoundingClientRect();a.push([(ev.clientX-r.left)/r.width,(ev.clientY-r.top)/r.height].map(v=>Math.min(1,Math.max(0,+v.toFixed(4)))));dots()};
async function next(){if(busy)return;busy=true;try{const r=await fetch("/blurry/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:L[p].id,a})});if(!r.ok)throw 0;$("e").textContent="";L[p].a=a;
if(p+1<L.length){p++;show()}else $("n").textContent="All done, thank you!"}catch(_){$("e").textContent="Not saved, try again"}busy=false}
$("next").onclick=next;$("back").onclick=()=>{if(p&&!busy){p--;show()}};onkeydown=ev=>{if(ev.key==" "||ev.key=="Enter"){ev.preventDefault();next()}};
fetch("/blurry/list").then(r=>r.json()).then(l=>{L=l;const k=l.findIndex(x=>!x.a);p=k<0?0:k;show()})
</script>"""

def folders_loop():
    """Sorts the folders after new answers, and looks for new photos every 10 minutes."""
    global everyone
    while True:
        try:
            if n := label_queue.add_new_cats():
                everyone = label_queue.cats()
                print(f"[new] {n} new cats on the sitting page", flush=True)
            for program in ("label_names.label_same_spot", "label_sitting.label_with_model"):  # their own programs, so their memory is free again after
                subprocess.run([sys.executable, "-m", f"server.data_curation.{program}"])
            print("[folders]", {" ".join(k): v for k, v in sorted(label_queue.build_folders().items())}, flush=True)
        except Exception as e:
            print(f"[folders] ERROR: {e!r}", flush=True)
        changed.wait(600)
        time.sleep(5)  # several answers in a row: sort once
        changed.clear()


if __name__ == "__main__":
    threading.Thread(target=folders_loop, daemon=True).start()
    threading.Thread(target=label_with_qwen.ask_loop, daemon=True).start()
    app.run("0.0.0.0", 8010, threaded=True)
