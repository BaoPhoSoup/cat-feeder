"""Label the photos automatically, and only ask you about the ones it can't work out.

    python -m server.data_curation.label_boxes.label_with_yolo                # every in-focus photo, one per 20 seconds
    python -m server.data_curation.label_boxes.label_with_yolo 2026-12-26     # one day
    python -m server.data_curation.label_boxes.label_with_yolo --every 60     # fewer photos

1. Two models scan each photo: the standard YOLO, slowly and in pieces, and our own model (OURS). On 185 photos neither
   had seen before, ours found 38 cats the slow scan missed, and the slow scan found 11 that ours missed.
2. Boxes in the same place in photos close in time are one cat ("track"). If both miss the cat in between, the spot
   is checked again: a weak hint there, or a picture that hasn't changed, means the cat is still there.
3. A track is trusted if one sighting is good (SURE) and there is a second one: in another photo, by the other model, or
   in the photos a few seconds before and after (the camera saves one per 5 seconds, only one per 20 is labelled).
   More than 2 cats in a photo can't be right, so that is always asked.
   A weak box that keeps coming back in exactly the same spot for hours is probably a thing (a helmet on the wall was
   200 questions in one night). That is asked once, and "no cat" then counts for every photo.
   One cat found, but our model has a weak hunch about a second one somewhere? Then the photo isn't used.
   Lights off (DARK)? Then the photo is left out: no question and no label.
   Around a moving cat there is a frame every second (a batch). A running cat is somewhere else a second later, so there
   its boxes don't have to overlap (JUMP). Frames where nothing moved since the last one used are left out (thin).
4. What's left is asked on http://raspberrypi.local:8002 (same keys as label_by_hand.py). One answer is used for the
   whole track, so there are far fewer questions than photos.

Boxes are just "cat" unless you name one (B or M): the name then goes to the whole track.

Automatic labels go to cat_data/boxes/ marked "by": "auto". They're redone on every run; your own are never touched.
Photos where nothing was seen are NOT labelled "no cat" by themselves, because YOLO may just have missed it.
Safe to stop and run again: finished scans are kept in cat_data/auto/. Next: python -m server.train.prepare_training_photos
"""
import argparse
import functools
import json
import os
import sys
import threading
import time

import cv2

from server import DETECTOR
from server.data_curation.label_boxes import label_by_hand as bc
from server.data_curation.label_boxes import label_by_hand_grid

GAP = 60  # seconds: longer without a sighting = a new track
HINT = 0.05  # weakest YOLO score that counts, and only where a cat was seen just before AND after
SEEN = 0.25  # score that starts a track
SURE = 0.7  # a track needs one sighting this good (and a second sighting), otherwise you get asked
OURS = DETECTOR  # our own model
SCANNED = (OURS.name, "yolo_cats_v4.pt", "yolo_cats_v2.pt", "yolo_cats_v1.pt")  # scans by these models are kept. Leave one out = its photos are scanned again
OURS_SEEN = 0.4  # ours is surer of real cats, so it gets a higher cutoff (below it: a hint)
OURS_HINT = 0.1
CATS = 2  # Belly and Miso
JUMP = 2  # seconds: between frames this close, a cat may have jumped to a new place
REACH = 0.5  # how far it can get in a second, as a part of the photo's width
SAME_SPOT = 0.8  # boxes overlapping this much = nothing moved
AROUND = 11  # seconds: how far before and after to look for a second sighting
SAME_PICTURE = 0.9  # how alike two pictures of a spot must be to say nothing moved (1 = identical)
CHECK_EVERY = 1800  # seconds: how often to ask about photos where nothing was seen
WHERE_EVERY = 600  # seconds: ask "where did it go?" at most this often. Until then those photos are just not used
THING_TIME = 3600  # seconds: weak boxes in one spot for at least this long, and at least THING_SEEN times = one question
THING_SEEN = 15
DARK = 10  # average brightness (0-255) below this = too dark to see a cat. At 14 you could still find one
SETTLE = 120  # seconds: while the camera runs, the newest photos wait this long, as the rules also use later photos
lock = threading.Lock()
model = None
ours = None  # loaded at the first scan
scans = {}  # photo -> {"boxes": [{"box", "conf", "who", "both"}], "hints": [box], "looks": {}, "ours": model name, "light": brightness}


@functools.lru_cache(maxsize=None)  # asked millions of times per refresh
def time_of(p):
    return time.mktime(time.strptime(f"{p.parent.parent.name[:4]}{p.stem}", "%Y%m%d_%H%M%S"))


label_file = functools.lru_cache(maxsize=None)(bc.label_file)  # same: asked thousands of times per answer


def overlap(a, b):
    """0 = apart, 1 = the same box."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def size_of(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def run_yolo(img, x, y, size, imgsz, conf):
    """Cats in the part of the photo that starts at x, y: [(score, box in the whole photo)]."""
    r = model(img[y:y + size[1], x:x + size[0]], classes=[15], imgsz=imgsz, conf=conf, verbose=False)[0].boxes
    return [(c, [int(a + x), int(b + y), int(d + x), int(e + y)])
            for c, (a, b, d, e) in zip(r.conf.tolist(), r.xyxy.tolist())]


def look_closer(img, box):
    """Look again with the box in the middle, so no tile edge cuts the cat in two. Best match or None."""
    h, w = img.shape[:2]
    side = min(max(640, int(1.6 * max(box[2] - box[0], box[3] - box[1]))), h, w)
    x = min(max((box[0] + box[2] - side) // 2, 0), w - side)
    y = min(max((box[1] + box[3] - side) // 2, 0), h - side)
    hits = [(c, b) for c, b in run_yolo(img, x, y, (side, side), 640, HINT) if overlap(b, box) >= 0.3]
    return max(hits, default=None)


def cache_file(p):
    return bc.DATA / "auto" / p.parent.parent.name / f"{p.stem}.json"


def save_scan(p):
    f = cache_file(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(scans[p]))
    tmp.replace(f)


def whole_cats(s):
    """The slow scan looks at pieces and can cut a cat in two. If our model has the same cat but clearly bigger, use that."""
    for b in s["boxes"]:
        h = max(s["hints"], key=lambda h: overlap(h, b["box"]), default=None)
        if h and overlap(h, b["box"]) >= 0.5 and size_of(h) > 1.3 * size_of(b["box"]):
            b["box"] = h
    return s


def find_cats(p):
    """Step 1: every cat the two models can find in one photo."""
    global ours
    if cache_file(p).exists():
        s = json.loads(cache_file(p).read_text())
        if s.get("ours") in SCANNED:
            scans[p] = whole_cats(s)
            return
    img = cv2.imread(str(p))
    if img is None:
        print(f"Can't read {p}, left out", flush=True)
        return
    h, w = img.shape[:2]
    hits = run_yolo(img, 0, 0, (w, h), 1280, SEEN)
    for x, y, _ in bc.cut_tiles(img):
        hits += run_yolo(img, int(x), int(y), (640, 640), 640, SEEN)
    boxes = []
    for conf, box in sorted(hits, reverse=True):
        if any(bc.is_same_cat(box, b["box"]) for b in boxes):
            continue
        again = look_closer(img, box)
        if again:
            conf, box = max(conf, again[0]), again[1]
        if any(bc.is_same_cat(box, b["box"]) for b in boxes):
            continue
        boxes.append({"box": box, "conf": conf, "who": None})
    if ours is None:
        ours = bc.load_yolo(OURS)
    found = ours(img, imgsz=640, conf=OURS_HINT, verbose=False)[0].boxes
    found = sorted(zip(found.conf.tolist(), found.xyxy.int().tolist()), reverse=True)
    for conf, box in found:
        if conf < OURS_SEEN:
            break
        same = next((b for b in boxes if bc.is_same_cat(box, b["box"])), None)
        if same is None:
            boxes.append({"box": box, "conf": conf, "who": None})
        elif overlap(box, same["box"]) >= 0.5:
            same.update(conf=max(conf, same["conf"]), both=True)
        elif size_of(box) > size_of(same["box"]):  # one of them only has part of the cat: use the whole one
            same.update(box=box, conf=max(conf, same["conf"]))
    scans[p] = whole_cats({"size": [w, h], "boxes": boxes, "hints": [b for _, b in found], "looks": {}, "ours": OURS.name})
    save_scan(p)


def is_dark(p):
    """Measured once per photo, then kept with its scan."""
    if "light" not in scans[p]:
        img = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        scans[p]["light"] = 255 if img is None else round(float(img.mean()), 1)
        save_scan(p)
    return scans[p]["light"] < DARK


def find_cat_again(p, box, neighbour):
    """Step 2: is the cat that was at `box` in the neighbour photo also in this one? Its box, or None."""
    hint = max(scans[p]["hints"], key=lambda b: overlap(b, box), default=None)
    if hint and overlap(hint, box) >= 0.5:
        return hint
    key = f"{box}{neighbour.stem}"
    looks = scans[p]["looks"]
    if key not in looks:
        img, other = cv2.imread(str(p)), cv2.imread(str(neighbour))
        hit = look_closer(img, box)
        if hit:
            looks[key] = hit[1]
        else:
            x1, y1, x2, y2 = box
            a, b = (cv2.cvtColor(i[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) for i in (img, other))
            alike = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0][0])
            looks[key] = box if alike >= SAME_PICTURE else None
        save_scan(p)
    return looks[key]


def score_nearby(p, box):
    """Best score of a cat in the same spot in the photos a few seconds before and after this one (0 = not there)."""
    global ours
    key, looks = f"around{box}", scans[p]["looks"]
    if key not in looks:
        best = 0
        for s in [s for s in range(-AROUND, AROUND + 1) if s]:
            name = time.strftime("%m%d_%H%M%S.jpg", time.localtime(time_of(p) + s))
            q = next((q for q in (p.parent.parent / d / name for d in ("cat", "no_cat")) if q.exists()), None)
            img = cv2.imread(str(q)) if q else None
            if img is None:
                continue
            if ours is None:
                ours = bc.load_yolo(OURS)
            r = ours(img, imgsz=640, conf=OURS_SEEN, verbose=False)[0].boxes
            best = max([best] + [c for c, b in zip(r.conf.tolist(), r.xyxy.tolist()) if overlap(b, box) >= 0.3])
        looks[key] = best
        save_scan(p)
    return looks[key]


def is_trusted(track):
    """One good sighting and a second one, see 3 above."""
    best = max(i["conf"] for i in track)
    if best >= SURE and (len(track) > 1 or track[0].get("both")):
        return True
    near = max(score_nearby(i["p"], i["box"]) for i in track)
    return max(best, near) >= SURE and (len(track) > 1 or near > 0)


labels = {}  # label file -> (when it last changed, its content)


def read_labels():
    """Every label. Only files that changed are read again, as this runs after each answer."""
    folder, now = bc.DATA / "boxes", {}
    for day in os.scandir(folder) if folder.exists() else []:
        for f in os.scandir(day) if day.is_dir() else []:
            if f.name.endswith(".json"):
                s = f.stat()
                changed, old = (s.st_mtime_ns, s.st_ino, s.st_size), labels.get(f.path)
                if not old or old[0] != changed:
                    with open(f.path) as text:
                        old = changed, json.load(text)
                now[f.path] = old
    labels.clear()
    labels.update(now)


@functools.lru_cache(maxsize=None)
def label_path(p):
    return str(label_file(p))


def label_of(p):
    return labels.get(label_path(p), (None, None))[1]


def my_label(p):
    """Your own label for this photo, or None (automatic ones don't count)."""
    d = label_of(p)
    return d if d and d.get("by") != "auto" else None


def just_answered(f):
    """Looks at the file itself, right before it is changed: your answer may be newer than read_labels()."""
    return f.exists() and json.loads(f.read_text()).get("by") != "auto"


def drop_twins(photos):
    """Leave out frames where nothing moved since the last one used: near-twins teach nothing and slow everything down.
    Kept: your own labels, one per 20 seconds, and every frame where a box moved, came or went."""
    out, last = [], None
    for p in photos:
        boxes = [b["box"] for b in scans[p]["boxes"]]
        if last and time_of(p) - time_of(last[0]) < 20:
            same = len(boxes) == len(last[1]) and all(any(overlap(b, o) >= SAME_SPOT for o in last[1]) for b in boxes)
            if same:
                if my_label(p):
                    out.append(p)
                continue
        out.append(p)
        last = p, boxes
    return out


def strong(i):
    return i["ok"] or i["conf"] >= SURE or bool(i.get("both"))


def is_believable(track):
    """A weak box that was only linked by a jump could be anything, unless the cat was surely seen before AND after it.
    So weak ends are cut off again and become tracks of their own."""
    parts = [[track[0]]]
    for i in track[1:]:
        if i.get("jump"):
            parts.append([i])
        else:
            parts[-1].append(i)
    good = [n for n, part in enumerate(parts) if any(strong(i) for i in part)]
    if not good:
        return [track]  # never surely seen: one question for the whole run
    middle = [i for part in parts[good[0]:good[-1] + 1] for i in part]
    return parts[:good[0]] + [middle] + parts[good[-1] + 1:]


def find_tracks(photos, mine):
    """Join boxes that stay in the same place. ok: True / False = you said so, None = only YOLO's word."""
    tracks, near = [], []  # near = the ones that can still go on
    for p in photos:
        w, h = scans[p]["size"]
        items = [dict(b, p=p, ok=None) for b in scans[p]["boxes"]]
        if mine[p]:
            if mine[p]["skip"]:
                continue
            yours = [dict(box=[int(b["x1"] * w), int(b["y1"] * h), int(b["x2"] * w), int(b["y2"] * h)], conf=1,
                          who=None if b["who"] == "cat" else b["who"], p=p, ok=True) for b in mine[p]["boxes"]]
            items = yours + [dict(i, ok=False) for i in items if not any(bc.is_same_cat(i["box"], y["box"]) for y in yours)]
        near = [t for t in near if time_of(p) - time_of(t[-1]["p"]) <= GAP]
        pairs = sorted(((overlap(i["box"], t[-1]["box"]), n, k) for n, i in enumerate(items) for k, t in enumerate(near)),
                       reverse=True)
        used_i, used_t = set(), set()
        for score, n, k in pairs:
            if score >= 0.3 and n not in used_i and k not in used_t:
                near[k].append(items[n])
                used_i.add(n)
                used_t.add(k)
        # A running cat: one box without a track and one track without a box, a second or two apart
        lost = [k for k, t in enumerate(near) if k not in used_t and 0 < time_of(p) - time_of(t[-1]["p"]) <= JUMP and t[-1]["ok"] is not False]
        found = [n for n, i in enumerate(items) if n not in used_i and i["ok"] is not False]
        if len(lost) == len(found) == 1:
            k, n = lost[0], found[0]
            a, b = near[k][-1]["box"], items[n]["box"]
            far = max(abs(a[0] + a[2] - b[0] - b[2]), abs(a[1] + a[3] - b[1] - b[3])) / 2
            if far <= REACH * w * (time_of(p) - time_of(near[k][-1]["p"])) and 1 / 4 < size_of(a) / max(size_of(b), 1) < 4:
                near[k].append(dict(items[n], jump=True))
                used_i.add(n)
        new = [[i] for n, i in enumerate(items) if n not in used_i]
        tracks += new
        near += new
    return [part for t in tracks for part in is_believable(t)]


def find_things(tracks):
    """Spots with only weak boxes that keep coming back for hours, like a helmet on the wall. One list of tracks each."""
    spots = []
    for t in tracks:
        if any(i["ok"] or i["conf"] >= SURE for i in t):
            continue
        spot = next((s for s in spots if overlap(s[0][0]["box"], t[0]["box"]) >= 0.5), None)
        if spot is None:
            spots.append([t])
        else:
            spot.append(t)
    return [s for s in spots if sum(len(t) for t in s) >= THING_SEEN
            and time_of(s[-1][-1]["p"]) - time_of(s[0][0]["p"]) >= THING_TIME]


def track_name(track, item):
    """Your nearest answer, or the only cat that was in the room, else None. The Belly vs Miso model isn't trusted
    here: on far-away cats it called Belly "Miso" at 97%."""
    yours = [i for i in track if i["ok"] and i["who"]]
    if yours:
        return min(yours, key=lambda i: abs(time_of(i["p"]) - time_of(item["p"])))["who"]
    return bc.ONE_CAT.get(item["p"].parent.name)


def work_out_labels(photos):
    """Steps 2 and 3. Returns {photo: boxes} for the automatic labels and {photo: (why, boxes)} for the questions."""
    read_labels()
    everything = [p for p in photos if p in scans]
    photos = [p for p in everything if not is_dark(p)]
    mine = {p: my_label(p) for p in photos}
    known = {p: [] for p in photos}  # boxes we trust
    ask = {}  # photo -> why
    hold = set()  # photos waiting for an answer about another photo
    maybe = {p: [] for p in photos}  # boxes to show as a draft, but not trusted
    tracks = find_tracks(photos, mine)
    not_cats = []  # spots of those things
    place = {p: n for n, p in enumerate(photos)}
    good = []  # tracks we trust
    same_question = set()  # tracks that are covered by one question about another track in the same spot
    for spot in find_things(tracks):
        spot = [t for t in spot if any(i["ok"] is False for i in t) or not is_trusted(t)]
        if any(i["ok"] is False for t in spot for i in t):  # you said it's not a cat
            tracks = [t for t in tracks if not any(t is s for s in spot)]
            not_cats.append(spot[0][0]["box"])
        elif spot:
            best = max(spot, key=lambda t: max(i["conf"] for i in t))
            same_question.update(id(t) for t in spot if t is not best)
    for t in tracks:
        said = [i for i in t if i["ok"] is not None]
        if said:  # your nearest yes / no decides
            t = [i for i in t if min(said, key=lambda s: abs(time_of(s["p"]) - time_of(i["p"])))["ok"]]
            if not t:
                continue
        elif not is_trusted(t):
            best = max(t, key=lambda i: i["conf"])
            if id(t) not in same_question:
                ask.setdefault(best["p"], "is this a cat?")
            for i in t:
                hold.add(i["p"])
                maybe[i["p"]].append({"box": i["box"], "who": track_name(t, i) or "cat"})
            continue
        good.append(t)
        for i in t:
            known[i["p"]].append({"box": i["box"], "who": track_name(t, i) or "cat"})
    for t in good:  # after all the boxes YOLO did see, or the same cat could be counted twice
        for a, b in zip(t, t[1:]):  # photos in between where YOLO missed it
            unsure = []
            for p in photos[place[a["p"]] + 1:place[b["p"]]]:
                if mine[p]:
                    continue
                n = a if time_of(p) - time_of(a["p"]) <= time_of(b["p"]) - time_of(p) else b
                box = find_cat_again(p, n["box"], n["p"])
                entry = {"box": box or n["box"], "who": track_name(t, n) or "cat"}
                if box:
                    if not any(bc.is_same_cat(box, k["box"]) for k in known[p]):
                        known[p].append(entry)
                else:
                    unsure.append(p)
                    hold.add(p)
                    maybe[p].append(entry)
            if unsure:
                ask.setdefault(unsure[len(unsure) // 2], "seen here just before and after: is it still there?")
    for p in photos:
        if len(known[p]) > CATS and not mine[p]:
            hold.add(p)
            ask[p] = f"{len(known[p])} boxes but only {CATS} cats: which are right?"
    # A cat that vanishes is often still there, and those are the ones YOLO must learn. So a photo with fewer cats than
    # before isn't trusted until the cat is back or you've said it's gone.
    expect, asked, last_asked = 0, False, 0
    for p in everything:
        if is_dark(p):
            expect, asked = 0, False  # lights off: nobody can say where the cat went
        elif mine[p]:
            last_asked = time_of(p)
            if not mine[p]["skip"]:
                expect, asked = min(len(known[p]), CATS), False
        elif len(known[p]) >= expect:
            expect, asked = min(len(known[p]), CATS), False
        else:
            hold.add(p)
            if not asked and time_of(p) - last_asked >= WHERE_EVERY:
                ask.setdefault(p, "a cat was here just before: where did it go?")
                asked, last_asked = True, time_of(p)
    for p in photos:
        if 0 < len(known[p]) < CATS and not mine[p]:
            seen = [k["box"] for k in known[p]] + not_cats
            if any(all(overlap(h, b) < 0.3 and not bc.is_same_cat(h, b) for b in seen) for h in scans[p]["hints"]):
                hold.add(p)  # maybe a second cat
    last = 0
    for p in photos:
        if mine[p] or known[p] or p in ask or p in hold:
            last = time_of(p)
        elif time_of(p) - last >= CHECK_EVERY:
            ask[p] = "nothing found: is that right?"
            last = time_of(p)
    ask = {p: why for p, why in ask.items() if not mine[p]}
    auto = {p: b for p, b in known.items() if b and not mine[p] and p not in ask and p not in hold}
    return auto, {p: (ask[p], known[p] + maybe[p]) for p in photos if p in ask}


def as_label(p, boxes):
    w, h = scans[p]["size"]
    return [{"x1": b["box"][0] / w, "y1": b["box"][1] / h, "x2": b["box"][2] / w, "y2": b["box"][3] / h,
             "who": b["who"]} for b in boxes]


def drop_newest(photos):
    """While the camera is running, leave out the newest photos. Everything older can be labelled right away."""
    last = max(photos, key=time_of, default=None)
    if last is None or time.time() - last.stat().st_mtime > 300:  # camera off: nothing more to wait for
        return photos
    return [p for p in photos if time_of(last) - time_of(p) >= SETTLE]


def update_labels(photos):
    """Write the automatic labels and refresh the questions. Can be called while the camera is running."""
    photos = drop_newest(photos)
    read_labels()
    auto, ask = work_out_labels(drop_twins([p for p in photos if p in scans]))
    for p in photos:
        f, old = label_file(p), label_of(p)
        if p in auto:
            boxes = as_label(p, auto[p])
            if (not old or old["boxes"] != boxes) and not just_answered(f):
                text = json.dumps({"photo": str(p.relative_to(bc.DATA)), "skip": False, "by": "auto", "boxes": boxes})
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(text)
                tmp.replace(f)
        elif old and not my_label(p) and not just_answered(f):
            f.unlink(missing_ok=True)  # an older automatic label we're no longer sure about
    bc.why.clear()
    bc.why.update({p: why for p, (why, _) in ask.items()})
    bc.drafts.clear()
    bc.drafts.update({p: as_label(p, boxes) for p, (_, boxes) in ask.items()})
    has_label = bc.labelled()
    bc.photos = [p for p in photos if p in ask or (p.parent.parent.name, p.stem) in has_label]
    yours = sum(my_label(p) is not None for p in photos)
    print(f"{len(photos)} photos: {len(auto)} labelled by itself, {yours} by you, {len(ask)} questions left, "
          f"{len(photos) - len(auto) - yours - len(ask)} not used", flush=True)


@bc.app.after_request
def use_answer(r):
    """Use each answer right away, so the next question is one it still needs."""
    if bc.request.path.startswith("/save/") and r.status_code == 200:
        with lock:
            update_labels(list(scans))
    return r


label_by_hand_grid.add_grid_page(sys.modules[__name__])  # the 4x4 page


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("day", nargs="?")
    args.add_argument("--every", type=int, default=20, help="seconds between photos")
    args = args.parse_args()
    model, _ = bc.load_models()
    todo = bc.find_photos(args.day, args.every)
    if not todo:
        raise SystemExit("No in-focus photos yet: run collect_frames.py first.")
    started = time.time()
    new = sum(not cache_file(p).exists() for p in todo)
    print(f"{len(todo)} photos, {new} still to scan", flush=True)
    for n, p in enumerate(todo, 1):
        find_cats(p)
        if n % 10 == 0 and new:
            print(f"  {n}/{len(todo)}, {(time.time() - started) / 60:.0f} min", flush=True)
    update_labels(list(scans))
    print("Questions: open http://raspberrypi.local:8002 (Ctrl+C to stop)", flush=True)
    bc.app.run(host="0.0.0.0", port=8002, threaded=True)
