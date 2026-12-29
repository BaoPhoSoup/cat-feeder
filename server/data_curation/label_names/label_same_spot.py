"""You name a cat once, and the name goes to every photo where that cat stayed in the same place. No name model needed.

1. Two photos in a row, at most 30 seconds apart, with a cat in almost the same spot = the same cat. Not if another cat touches that spot.
   A running cat gets no name: it's too hard to tell who it is, and following it mixes up the two cats.
2. A name you gave goes to the whole group. Exactly two cats in a photo, and one is Belly? Then the other one is Miso.
3. Two of your names in one group that don't agree = the whole group gets no name.
4. Groups without a name can get one from Claude, who looks at the pictures (claude_names.json). Yours always win.
Groups without a name, biggest first, are on http://<server>:8010/?more. One tap there names the whole group.

    ~/venv/bin/python -m server.data_curation.label_names.label_same_spot     # cat_data/sit/spread_names.json and cat_data/sit/ask_names.json
"""
import collections
import datetime as dt
import json

from server.data_curation.label_sitting import label_queue as cf

SAME, OTHER, GAP = 0.3, 0.1, 30  # boxes overlap this much = same spot, less than this = not touching, seconds
SURE = 0.4  # same cutoff as the camera
BIG = 120  # pixels: smaller cats are too hard to name
MANY = 60  # questions on the page at most
FRAMES = 6  # pictures from before and after, to see the cat better
FLIP = {"belly": "miso", "miso": "belly"}


def seconds(stem):
    return dt.datetime.strptime("2026" + stem[:11], "%Y%m%d_%H%M%S").timestamp()


def read_photos():
    """Every photo with a cat -> boxes from 0 to 1. A checked label wins from our own scan. Also the names you gave: (photo, box, name)."""
    boxes, given = {}, []
    for f in cf.DATA.glob("auto/20*/*.json"):
        d = json.loads(f.read_text())
        w, h = d["size"]
        boxes[f.stem] = [[b["box"][0] / w, b["box"][1] / h, b["box"][2] / w, b["box"][3] / h] for b in d["boxes"] if b["conf"] >= SURE]
    for f in cf.DATA.glob("boxes/20*/*.json"):
        d = json.loads(f.read_text())
        if d.get("skip"):
            boxes.pop(f.stem, None)
            continue
        boxes[f.stem] = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in d["boxes"]]
        if d.get("by", "you") == "you":
            given += [(f.stem, q, b["who"]) for q, b in zip(boxes[f.stem], d["boxes"]) if b.get("who") in FLIP]
    for f, g in zip(shots := sorted(cf.DATA.glob("photos/20*/*/*.jpg"), key=lambda f: f.name), shots[1:]):
        if f.stat().st_size == g.stat().st_size and f.read_bytes() == g.read_bytes():  # exactly the same picture twice: the camera was frozen
            boxes.pop(g.stem, None)
    mine = cf.load("your_answers.json")
    for c in [*cf.cats(), *(cf.load("ask_names.json") or [])]:
        if mine.get(c["id"]) in FLIP:
            stem = c["photo"].split("/")[-1][:-4]
            boxes.setdefault(stem, [c["box"]])
            given.append((stem, c["box"], mine[c["id"]]))
    return {s: b for s, b in boxes.items() if b}, given


def group_by_spot(boxes):
    """(photo, number of the box) -> group."""
    up = {(s, i): (s, i) for s in boxes for i in range(len(boxes[s]))}

    def top(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    order = sorted(boxes, key=seconds)
    for a, b in zip(order, order[1:]):
        if seconds(b) - seconds(a) > GAP:
            continue
        for i, p in enumerate(boxes[a]):
            near = [j for j, q in enumerate(boxes[b]) if cf.overlap(p, q) >= OTHER]
            if len(near) == 1 and cf.overlap(p, boxes[b][near[0]]) >= SAME and sum(cf.overlap(q, boxes[b][near[0]]) >= OTHER for q in boxes[a]) == 1:
                up[top((a, i))] = top((b, near[0]))
    return {x: top(x) for x in up}


def size(c):
    return max((c["box"][2] - c["box"][0]) * 2304, (c["box"][3] - c["box"][1]) * 1296)


def pick_examples(c, boxes, group, members):
    """Other photos of the same stay, spread over time. From each part of the stay the biggest picture of the cat."""
    stem = c["photo"].split("/")[-1][:-4]
    mine = next((group[stem, i] for i, b in enumerate(boxes.get(stem, [])) if cf.overlap(b, c["box"]) >= 0.6), None)
    stay = members.get(mine, [])
    parts = [stay[len(stay) * k // FRAMES:len(stay) * (k + 1) // FRAMES] for k in range(FRAMES)]
    return [max(p, key=size) for p in parts if p]


def copy_names():
    boxes, given = read_photos()
    group = group_by_spot(boxes)
    names = collections.defaultdict(set)
    for stem, box, who in given:
        n = max(range(len(boxes[stem])), key=lambda i: cf.overlap(box, boxes[stem][i]))
        if cf.overlap(box, boxes[stem][n]) >= 0.6:
            names[group[stem, n]].add(who)
    both = [(group[s, 0], group[s, 1]) for s, b in boxes.items() if len(b) == 2 and cf.overlap(*b) < 0.05]
    direct = {g: set(w) for g, w in names.items()}
    for a, b in both:
        names[a] |= {FLIP[w] for w in direct.get(b, ())}
        names[b] |= {FLIP[w] for w in direct.get(a, ())}
    for c in cf.load("claude_names.json") or []:  # Claude named these by eye. Only for groups where you said nothing
        stem = c["photo"].split("/")[-1][:-4]
        for i, b in enumerate(boxes.get(stem, [])):
            if cf.overlap(b, c["box"]) >= 0.6 and not names[group[stem, i]]:
                names[group[stem, i]] = {c["who"]}
    out, open_, members = [], collections.defaultdict(list), collections.defaultdict(list)
    for (s, i), g in group.items():
        c = {"photo": f"photos/2026-{s[:2]}-{s[2:4]}/cat/{s}.jpg", "box": boxes[s][i], "time": str(dt.datetime.fromtimestamp(seconds(s)))}
        members[g].append(c)
        if len(names[g]) == 1:
            out.append({**c, "who": next(iter(names[g])), "group": "|".join(map(str, g))})
        elif not names[g]:
            open_[g].append(c)
    for stay in members.values():
        stay.sort(key=lambda c: c["time"])
    mine, skip = cf.load("your_answers.json"), set()  # you couldn't tell: don't ask about that group again
    for c in cf.load("ask_names.json") or []:
        if mine.get(c["id"]) == "unsure":
            stem = c["photo"].split("/")[-1][:-4]
            skip |= {group[stem, i] for i, b in enumerate(boxes.get(stem, [])) if cf.overlap(b, c["box"]) >= 0.6}
    ask = []
    for g in sorted(open_.keys() - skip, key=lambda g: -len(open_[g])):
        best = max(open_[g], key=size)  # the biggest picture of the cat is the easiest to name
        if size(best) >= BIG and len(ask) < MANY:
            stem = best["photo"].split("/")[-1][:-4]
            ask.append({"id": f"more_{stem}_{int(best['box'][0] * 1000)}", **best, "names": len(open_[g])})
    return out, ask, given, len(group), sum(len(w) > 1 for w in names.values()), lambda c: pick_examples(c, boxes, group, members)


def main():
    out, ask, given, total, clash, more = copy_names()
    old = cf.load("ask_names.json") or []
    mine = cf.load("your_answers.json")
    new = {c["id"] for c in ask}
    ask = [c for c in ask if c["id"] not in mine] + [c if c["id"] in mine else {**c, "names": 0} for c in old if c["id"] in mine or c["id"] not in new]
    ask = [{**c, "frames": more(c)} for c in ask]
    # answered ones stay, their names are still needed. The others stay with 0, hidden, so a page that is still open keeps working
    for name, d in (("spread_names.json", out), ("ask_names.json", ask)):
        tmp = (cf.SIT / name).with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(cf.SIT / name)
    n = collections.Counter(c["who"] for c in out)
    print(f"[names] you named {len(given)}, now {len(out)} of {total} cats have a name {dict(n)}, {clash} groups don't agree, "
          f"{len([c for c in ask if c['id'] not in mine and c['names']])} questions that would name {sum(c['names'] for c in ask if c['id'] not in mine)} more", flush=True)


if __name__ == "__main__":
    main()
