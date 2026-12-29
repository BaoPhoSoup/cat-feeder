"""auto_label.py for the server: runs all the time and scans new photos as the Pi sends them.

Started by the cat-label service. auto_label.py still does all the work; this only adds the loop around it.
Labels and questions are refreshed about once a minute, also while the camera runs: auto_label.settled() leaves out
the newest photos until the rules can use the ones after them. While you're answering, each answer refreshes them.
follow_cat.py adds the frames around a moving cat that auto_label.py couldn't work out, checked by Qwen.
"""
import threading
import time

import auto_label as al
import follow_cat
import pick_frames
import track_loop

bc = al.bc
EVERY = 60  # seconds between refreshes
IN_USE = 120  # seconds since the last answer = you're probably still answering
last_used = 0
unreadable = set()
plain_update = al.update
plain_get_photo = bc.get_photo
plain_work_out = al.work_out
follow_cat.al = al


def by_time(p):
    return p.parent.parent.name, p.stem


def update(photos):
    """Photos can arrive late, and tracks only work in time order."""
    plain_update(sorted(photos, key=by_time))


def get_photo(day, stem):
    """Also finds a photo that stopped being a question while it was on your screen, so its answer still saves."""
    for p in list(al.scans):
        if p.stem == stem and p.parent.parent.name == day:
            return p
    return plain_get_photo(day, stem)


def work_out(photos):
    return follow_cat.add(*plain_work_out(photos))


def answers():
    """How many labels were made by you or Claude."""
    return sum(d.get("by") != "auto" for _, d in list(al.labels.values()))


al.work_out = work_out
al.update = update  # auto_label.py's own "use each answer right away" goes through this too
bc.get_photo = get_photo


@bc.app.before_request
def used():
    global last_used
    if bc.request.path.startswith(("/save/", "/boxes/")):
        last_used = time.time()


def scan_new(limit=None):
    todo = [p for p in bc.find_photos() if p not in al.scans and p not in unreadable][:limit]
    new = sum(not al.cache_file(p).exists() for p in todo)
    started = time.time()
    for p in todo:
        al.scan(p)
        if p not in al.scans:
            unreadable.add(p)
    if new:
        print(f"scanned {new} photos, {(time.time() - started) / new:.1f} s each", flush=True)
    return len(todo)


def refresh():
    """Returns how long it took and whether some photos were still too new to use."""
    started = time.time()
    with al.lock:
        photos = list(al.scans)
        al.update(photos)
        return time.time() - started, len(al.settled(photos)) < len(photos)


def loop(too_new):
    waiting, next_refresh, next_log, had = too_new, 0, 0, answers()
    while True:
        try:
            pick_frames.run(limit=20)  # 3 frames a second come in, the best one of each second stays
            waiting = bool(scan_new(limit=20)) or waiting
            now = time.time()
            if answers() != had and now - last_used > IN_USE:  # new answers also settle frames around them
                had = answers()
                follow_cat.forget()
            followed = follow_cat.step()
            if followed:
                waiting = True
                print(f"followed the cat through {followed} frames: {len(follow_cat.found)} labels where YOLO and Qwen "
                      f"agree, {len(follow_cat.doubt)} unsure", flush=True)
            now = time.time()
            if waiting and now >= next_refresh and now - last_used > IN_USE:
                took, waiting = refresh()
                next_refresh = time.time() + max(EVERY, 5 * took)  # slower when there are thousands of photos
                if took > 10:
                    print(f"refresh took {took:.0f} s", flush=True)
            if now >= next_log:
                next_log = now + 3600
                track_loop.write()
        except Exception as e:  # print it instead of silently stopping
            print(f"[loop] ERROR: {e!r}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    al.model, _ = bc.load_models()
    scan_new()
    follow_cat.load()
    _, too_new = refresh()
    threading.Thread(target=loop, args=(too_new,), daemon=True).start()
    print("Questions: open http://<server>:8002", flush=True)
    bc.app.run(host="0.0.0.0", port=8002, threaded=True)
