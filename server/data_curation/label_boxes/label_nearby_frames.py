"""Steps 5 and 6 of the data curation plan: follow a moving cat 5 seconds back and forward, and let Qwen check each box.

label_with_yolo.py leaves many frames around a running cat without a label: it lost the cat for a moment, or saw a faint
thing somewhere else. For those frames only:
5. Our newest model looks twice (640 and 1280). A sure box counts. A faint one only near a sure box, a few seconds away.
6. Qwen gets each box cut out: cat or not a cat? If YOLO and Qwen agree on the whole frame, it gets an automatic label.
   If they don't, nothing is guessed: the frame becomes a question (Claude answers those).
   The labels label_with_yolo.py made by itself get a check too, see check_label(). Qwen says "no" twice? Then the label waits for an
   answer. Did it leave out a second cat? If YOLO and both of Qwen's questions say so, that cat gets a box. If they
   disagree, the frame waits for an answer too.
A spot you or Claude already said "not a cat" about isn't asked again that day, unless Qwen does see a cat there.
In test and validation times (tests/held_back.txt) no label is made or changed, or a model would be tested on its own
answers. The labels there are only checked: cat_data/follow/check_by_eye.json lists the doubtful ones.
Qwen off, or Minecraft on? Then the frames wait. Everything looked up is kept in cat_data/follow/, so nothing is done twice.
run_data_curation.py runs this: follow_cats() in the loop, add_labels() each time the labels are worked out.
"""
import base64
import json
import time
import urllib.error
import urllib.request
from bisect import bisect_left, bisect_right
from collections import deque

import cv2

from server import DETECTOR, REPO

NEAR = 5  # seconds to go back and forward from a frame with a cat
SURE = 0.4  # same cutoff as the camera
FAINT = 0.1  # weakest box that is looked at, and only near a sure one
WEAK = 0.25  # a cat below this is always a question: Qwen sometimes calls a person's back a cat
TOUCH = 0.05  # two boxes this close (as a part of the biggest side) can be one cat and its tail
REACH = 0.5  # how far a cat can get in a second, as a part of the photo's width (same as label_with_yolo.py)
SAME_SPOT = 0.8  # boxes overlapping this much = nothing moved
TWIN = 20  # seconds: a frame where nothing moved since a label this recent teaches nothing new
CATS = 2
ASK_EVERY = 30  # seconds: at most one question in this time. Its answer often settles the frames around it too
ENV = REPO / ".env"  # address and key of the home AI, and the name its use is counted under
VOUCHED = 1800  # seconds: a cat you or Claude boxed in the same spot this recently counts more than Qwen's "no"
REST = 120  # seconds to wait when Qwen is off or busy
PROMPT = ("Security camera crop from an apartment with two brown tabby cats. Is there a real cat, or part of one such as a "
          "tail, an ear or a back, anywhere in this picture? Clothes, hair, shoes, toys, dolls, bags and furniture are not "
          "cats. Answer with one word: yes or no.")
AGAIN = ("Security camera crop from an apartment with two dark tabby cats. "
         "A curled-up cat can look like a round, dark, furry shape without a face, for example lying in a pink and white "
         "window bed. Is there a cat, or part of one, in this picture? People, hair, clothes and toys are not cats. "
         "Answer with one word: yes or no.")
EXTRA = 0.15  # a box this sure in an automatic label's photo could be a cat the label left out
al = None  # label_with_yolo, set by run_data_curation.py
model = None
off_until = 0
cache = {}  # photo -> {"model", "boxes": [[x1, y1, x2, y2, score]], "qwen": {"x1,y1,x2,y2": True}, "found": boxes}
found = {}  # photo -> boxes, agreed by YOLO and Qwen
doubt = {}  # photo -> (why, boxes)


class QwenOff(Exception):
    pass


def load():
    """What was found before a restart."""
    for p in list(al.scans):
        if cache_file(p).exists():
            cache[p] = json.loads(cache_file(p).read_text())
            if cache[p].get("found"):
                found[p] = cache[p]["found"]
            if cache[p].get("check"):
                checked[p] = cache[p]["check"]


def held_back(p, rows=[], read=[0]):
    """True in a test or validation time."""
    f = al.bc.DATA / "tests/held_back.txt"
    if time.time() - read[0] > 60:
        read[0] = time.time()
        rows[:] = [r.split()[:3] for r in f.read_text().splitlines() if r.strip()]
    clock = f"{p.stem[5:7]}:{p.stem[7:9]}"
    return any(p.parent.parent.name == day and a <= clock < b for day, a, b in rows)


def inside(a, b):
    """How much of the smaller box lies in the other one (0-1)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max(1, min(al.size_of(a), al.size_of(b)))


def cache_file(p):
    return al.bc.DATA / "follow" / p.parent.parent.name / f"{p.stem}.json"


def save_result(p):
    f = cache_file(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache[p]))
    tmp.replace(f)


def find_cats(p):
    """Our newest model, twice: 1280 finds far-away cats, 640 finds close and blurry ones."""
    name = str(model.ckpt_path).split("/")[-1]
    if p not in cache and cache_file(p).exists():
        cache[p] = json.loads(cache_file(p).read_text())
    if cache.get(p, {}).get("model") != name:
        qwen = cache.get(p, {}).get("qwen", {})  # these answers don't depend on the model
        img, hits = cv2.imread(str(p)), []
        for size in (640, 1280) if img is not None else ():
            r = model(img, imgsz=size, conf=FAINT, verbose=False)[0].boxes
            hits += [(c, [int(v) for v in b]) for c, b in zip(r.conf.tolist(), r.xyxy.tolist())]
        boxes = []
        for c, b in sorted(hits, reverse=True):
            if all(inside(b, o) < 0.6 for o in boxes):
                boxes.append([*b, round(c, 3)])
        cache[p] = {"model": name, "boxes": boxes, "qwen": qwen}
        save_result(p)
    return cache[p]["boxes"]


def ask_qwen(p, box, again=False):
    """True = Qwen sees a cat in this box. again: the second question, which also knows curled-up cats but takes a helmet or
    a doll for a cat more often. Tested on 234 boxes: it saw all 72 cats, and a cat in 42 of 162 other things."""
    key = ",".join(str(v) for v in box[:4])
    said = cache.setdefault(p, {"model": "", "boxes": [], "qwen": {}}).setdefault("again" if again else "qwen", {})
    if key not in said:
        t = al.time_of(p)
        for u, question, b, yes in reversed(recent):  # same spot, less than a minute ago: same answer (562 of 567 times)
            if question == again and abs(u - t) <= 60 and al.overlap(b, box) >= 0.9:
                said[key] = yes
                save_result(p)
                return yes
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        m = int(0.12 * max(box[2] - box[0], box[3] - box[1])) + 20
        cut = img[max(box[1] - m, 0):min(box[3] + m, h), max(box[0] - m, 0):min(box[2] + m, w)]
        s = 448 / max(cut.shape[:2])
        cut = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        jpg = base64.b64encode(cv2.imencode(".jpg", cut, [1, 90])[1]).decode()
        env = dict(line.split("=", 1) for line in ENV.read_text().splitlines() if "=" in line and line[0] != "#")
        body = {"model": "main", "temperature": 0, "max_tokens": 20, "reasoning_effort": "none", "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpg}},
                                         {"type": "text", "text": AGAIN if again else PROMPT}]}]}
        try:
            r = urllib.request.urlopen(urllib.request.Request(
                env["OPENAI_BASE_URL"] + "/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer " + env["OPENAI_API_KEY"],
                 "OpenAI-Project": env["OPENAI_PROJECT_ID"]}), timeout=60)
            if r.headers.get("x-litellm-model-group") != "main" or r.headers.get("x-litellm-attempted-fallbacks") != "0":
                raise QwenOff("a smaller model is standing in")
            answer = json.load(r)["choices"][0]["message"]["content"].strip().lower()
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, ValueError) as e:
            raise QwenOff(repr(e)) from None
        if not answer.startswith(("yes", "no")):
            raise QwenOff(f"strange answer {answer[:40]!r}")
        said[key] = answer.startswith("yes")
        recent.append((t, again, box[:4], said[key]))
        save_result(p)
    return said[key]


def label_boxes(p):
    """Boxes of the label this photo already has, in pixels, or None."""
    d = al.label_of(p)
    if not d or d["skip"]:
        return None
    w, h = al.scans[p]["size"]
    return [[int(b["x1"] * w), int(b["y1"] * h), int(b["x2"] * w), int(b["y2"] * h)] for b in d["boxes"]]


def could_be(b, o, w, seconds):
    """Could the cat in box o have become box b this many seconds later (or earlier)?"""
    if inside(b, o) > 0.3:
        return True
    far = max(abs(b[0] + b[2] - o[0] - o[2]), abs(b[1] + b[3] - o[1] - o[3])) / 2
    return 0 < seconds <= al.JUMP and far <= REACH * w * seconds and 1 / 4 < al.size_of(b) / max(al.size_of(o), 1) < 4


def is_same(a, b):
    return len(a) == len(b) and all(any(al.overlap(x, y) >= SAME_SPOT for y in b) for x in a)


def touching(a, b):
    m = TOUCH * max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return a[0] - m < b[2] and b[0] - m < a[2] and a[1] - m < b[3] and b[1] - m < a[3]


def decide_label(p, near, not_cats, ask=ask_qwen):
    """(boxes, None) = YOLO and Qwen agree, (boxes, why) = a question, None = nothing to use here.
    near: [(seconds away, sure boxes)] of the frames around it. not_cats: spots that were answered "not a cat".
    Tested on 309 frames of Dec 28 labelled by eye: 177 got a label, 170 of those were right."""
    w = al.scans[p]["size"][0]
    boxes = [b for b in find_cats(p) if b[4] >= SURE or any(could_be(b, o, w, abs(s)) for s, sure in near for o in sure)]
    yes = [b for b in boxes if b[4] >= SURE and ask(p, b)]
    if len(yes) < CATS:  # both cats found? Then faint boxes don't matter
        yes += [b for b in boxes if b[4] < SURE and ask(p, b)]
    no = [b for b in boxes if b not in yes and b[4] >= SURE and not any(al.overlap(b, s) >= 0.5 for s in not_cats)]
    yes += [b for b in no if is_vouched(p, [b[:4]])]
    no = [b for b in no if b not in yes]
    if not yes and not no:
        return None
    before = max((len(sure) for s, sure in near if s < 0), default=0)
    after = max((len(sure) for s, sure in near if s > 0), default=0)
    why = None
    if len(yes) > CATS:
        why = f"{len(yes)} boxes but only {CATS} cats: which are right?"
    elif no and len(yes) < CATS:  # both cats found? Then the rest can't be a cat
        why = "YOLO says cat, Qwen says no: is this a cat?"
    elif len(yes) == CATS and touching(*yes):
        why = "two boxes close together: two cats, or one and its tail?"
    elif len(yes) < min(before, after, CATS):
        why = "seen just before and after: where is the other cat?"
    elif len(yes) < min(max(before, after), CATS):
        return None  # maybe the other cat just left, maybe YOLO missed it
    elif any(b[4] < WEAK for b in yes):
        why = "only a faint cat: is this one?"
    return [b[:4] for b in (yes + no if why else yes)], why


def read_hand_labels():
    """Sorts out your and Claude's labels: day -> [(time, boxes)], and day -> spots in them that YOLO took for a cat."""
    global hand, things
    h, t = {}, {}
    for p in list(al.scans):
        boxes = label_boxes(p) if al.my_label(p) else None
        if boxes is not None:
            day = p.parent.parent.name
            h.setdefault(day, []).append((al.time_of(p), boxes))
            t.setdefault(day, []).extend(b[:4] for b in cache.get(p, {}).get("boxes", ())
                                         if b[4] >= EXTRA and all(inside(b, y) < 0.3 for y in boxes))
    hand, things = h, t


def follow_cats(seconds=20):
    """Works through the frames near a cat for about this long. Returns how many frames got a new outcome."""
    global model, off_until
    if time.time() < off_until:
        return 0
    if model is None:
        from server.data_curation import pick_frames
        if pick_frames.model is None:
            pick_frames.model = al.bc.load_yolo(DETECTOR)
        model = pick_frames.model
    started, new = time.time(), 0
    read_hand_labels()
    days, tests = {}, {}
    for p in al.drop_newest(list(al.scans)):
        (tests if held_back(p) else days).setdefault(p.parent.parent.name, []).append(p)
    try:
        for day in sorted(days, reverse=True):  # the newest first
            photos = sorted(days[day], key=al.time_of)
            times = [al.time_of(p) for p in photos]
            spots = things.get(day, [])
            last = 0, []  # the newest label from here: (time, boxes)
            for n, p in enumerate(photos):
                if p in found:
                    last = times[n], found[p]
                if p in found or p in doubt or p in passed or p in checked or al.my_label(p) or al.label_of(p):
                    continue
                if time.time() - started > seconds:
                    return new
                near = []
                for q in photos[bisect_left(times, times[n] - NEAR):bisect_right(times, times[n] + NEAR)]:
                    if q is not p:
                        sure = label_boxes(q)
                        near.append((al.time_of(q) - times[n], q, sure))
                if not any(sure or any(b["conf"] >= al.SURE or b.get("both") for b in al.scans[q]["boxes"]) for _, q, sure in near):
                    continue  # no cat within reach
                if al.is_dark(p):
                    passed.add(p)
                    continue
                if times[n] - last[0] < TWIN and is_same([b[:4] for b in find_cats(p) if b[4] >= SURE], last[1]):
                    passed.add(p)  # nothing moved: add_labels() would leave it out anyway, so don't bother Qwen
                    continue
                near = [(s, sure if sure is not None else [b[:4] for b in find_cats(q) if b[4] >= SURE]) for s, q, sure in near]
                answer = decide_label(p, near, spots)
                if answer is None:
                    passed.add(p)
                elif answer[1]:
                    doubt[p] = answer[1], answer[0]
                else:
                    found[p] = cache[p]["found"] = answer[0]
                    last = times[n], answer[0]
                    save_result(p)
                new += 1
        for group in (days, tests):  # the labels label_with_yolo.py made by itself. In test times this only makes a list
            for day in sorted(group, reverse=True):
                for p in group[day]:
                    if al.my_label(p):  # what YOLO sees next to the right boxes = things that are no cat, see read_hand_labels()
                        find_cats(p)
                        if time.time() - started > seconds:
                            return new
                for p in group[day]:
                    if p in checked or p in found or al.my_label(p) or not label_boxes(p):
                        continue
                    if time.time() - started > seconds:
                        return new
                    checked[p] = cache[p]["check"] = check_label(p)
                    save_result(p)
                    new += any(checked[p][k] for k in ("wrong", "more", "unsure"))
    except QwenOff as e:
        off_until = time.time() + REST
        print(f"Qwen isn't answering ({e}), trying again in {REST // 60} minutes", flush=True)
    return new


passed = set()  # nothing to label in these
checked = {}  # automatic label -> what check_label() found
hand, things = {}, {}  # see read_hand_labels()
recent = deque(maxlen=200)  # Qwen's last answers: (time, which question, box, yes or no)


def check_label(p):
    """Looks at a label label_with_yolo.py made by itself: boxes that are no cat, cats it left out, and spots Qwen isn't sure about."""
    seen, have = find_cats(p), label_boxes(p)
    wrong = [b for b in have if not ask_qwen(p, b) and not ask_qwen(p, b, again=True)]
    more, unsure = [], []
    for b in seen:
        if b[4] < EXTRA or any(al.overlap(b, h) >= 0.3 or inside(b, h) >= 0.6 for h in have) or not ask_qwen(p, b, again=True):
            continue
        # faint, or against another box? Often a reflection, or the same cat's tail or head
        sure = b[4] >= WEAK and not any(touching(b, h) for h in have) and ask_qwen(p, b)
        (more if sure else unsure).append(b[:4])
    return {"have": have, "wrong": wrong, "more": more, "unsure": unsure}


def settle_spots(p, c):
    """(cats to add, spots that need an answer). One answer about a spot counts for the frames around it: a cat for half an
    hour, "not a cat" for the whole day. Without that, one blanket under the table held back 130 of 380 labels."""
    more, unclear = [], []
    for b in c["more"] + c["unsure"]:
        thing = any(al.overlap(b, s) >= 0.5 for s in things.get(p.parent.parent.name, []))
        if is_vouched(p, [b]) and not any(touching(b, h) for h in c["have"]) or b in c["more"] and not thing:
            more.append(b)
        elif b in c["more"] or not thing:
            unclear.append(b)
    return more, unclear


def list_doubtful():
    """Test and validation labels are never changed here. This lists the ones to look at by eye."""
    rows = {}
    for p, c in list(checked.items()):
        if held_back(p) and not al.my_label(p):
            more, unclear = settle_spots(p, c)
            wrong = [] if is_vouched(p, c["wrong"]) else c["wrong"]
            if wrong or more or unclear:
                rows[p.stem] = {"have": c["have"], "wrong": wrong, "more": more, "unsure": unclear}
    f = al.bc.DATA / "follow/check_by_eye.json"
    f.with_suffix(".tmp").write_text(json.dumps(rows))
    f.with_suffix(".tmp").replace(f)


def drop_open_questions():
    """After new answers the frames around them can turn out differently, so the open questions are decided again (Qwen's
    and YOLO's answers are kept, so that takes no time)."""
    doubt.clear()


def is_vouched(p, boxes):
    """Did you or Claude box a cat in each of these spots shortly before or after?"""
    near = [b for t, bs in hand.get(p.parent.parent.name, []) if abs(t - al.time_of(p)) <= VOUCHED for b in bs]
    return all(any(al.overlap(b, s) >= 0.5 for s in near) for b in boxes)


def was_asked(p, boxes, asked):
    """Is there already a question about these spots from the last half hour? Its answer settles this one too, see is_vouched()."""
    return any(al.time_of(p) - al.time_of(q) <= VOUCHED and all(any(al.overlap(b, o) >= 0.5 for o in old) for b in boxes)
               for q, old in asked)


def add_labels(auto, ask):
    """Adds the agreed labels and the questions to what label_with_yolo.work_out_labels() found."""
    agreed, open_ = dict(found), dict(doubt)  # copies: follow_cats() may be adding to them right now
    read_hand_labels()
    asked = []  # (photo, spots that need an answer)
    for p in sorted([p for p in auto if p in checked and not held_back(p)], key=al.time_of):
        c = checked[p]
        if len(c["have"]) != len(auto[p]) or not all(any(al.overlap(b["box"], h) >= 0.9 for h in c["have"]) for b in auto[p]):
            checked.pop(p)  # the label changed since, so it gets checked again
            continue
        no, (more, unclear) = c["wrong"], settle_spots(p, c)
        if no and not is_vouched(p, no):
            why = "YOLO says cat, Qwen says no: is this a cat?"
        elif unclear or len(auto[p]) + len(more) > CATS:
            no, why = unclear or more, "maybe a cat without a box: is it one?"
        else:
            auto[p] = auto[p] + [{"box": b, "who": "cat"} for b in more]
            continue
        boxes = auto.pop(p)  # not used until there's an answer: a cat without a box would teach YOLO that it isn't one
        if not was_asked(p, no, asked):
            asked.append((p, no))
            ask.setdefault(p, (why, boxes + [{"box": b, "who": "cat"} for b in no if b not in c["wrong"]]))
    list_doubtful()
    known = {}  # photo -> boxes, for the twins check
    for p in al.scans:
        if p in auto:
            known[p] = [b["box"] for b in auto[p]]
        elif al.my_label(p):
            known[p] = label_boxes(p)
    todo = [p for p in (*agreed, *open_) if p not in known]
    last, last_asked, asked = None, 0, []
    for p in sorted([*known, *todo], key=al.time_of):
        if p in known:
            if known[p] is not None:
                last = p, known[p]
            continue
        boxes = agreed[p] if p in agreed else open_[p][1]
        if last and al.time_of(p) - al.time_of(last[0]) < TWIN and is_same(boxes, last[1]):
            continue
        if p in agreed:
            auto[p] = [{"box": b, "who": al.bc.ONE_CAT.get(p.parent.name, "cat")} for b in boxes]
            ask.pop(p, None)
            last = p, boxes
        elif p not in ask and al.time_of(p) - last_asked >= ASK_EVERY and not was_asked(p, boxes, asked):
            asked.append((p, boxes))
            ask[p] = open_[p][0], [{"box": b, "who": "cat"} for b in boxes]
            last_asked = al.time_of(p)
    return auto, ask
