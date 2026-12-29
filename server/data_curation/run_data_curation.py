"""label_with_yolo.py for the server: runs all the time and scans new photos as the Pi sends them.

Started by the cat-label service. label_with_yolo.py still does all the work; this only adds the loop around it.
Labels and questions are refreshed about once a minute, also while the camera runs: label_with_yolo.drop_newest() leaves out
the newest photos until the rules can use the ones after them. While you're answering, each answer refreshes them.
label_nearby_frames.py adds the frames around a moving cat that label_with_yolo.py couldn't work out, checked by Qwen.
"""
import subprocess
import sys
import threading
import time

from server.data_curation import pick_frames
from server.data_curation.label_boxes import label_nearby_frames, label_with_yolo as al
from server.grafana import report_daily_labels

bc = al.bc
ALSO_RUN = ("data_curation.label_sitting.label_by_hand", "grafana.report_model_runs",  # the sitting and name labels, and the numbers for Grafana
            "events.save_events", "events.send_messages")  # what the camera saw, and messages to the owner's phone
EVERY = 60  # seconds between refreshes
IN_USE = 120  # seconds since the last answer = you're probably still answering
last_used = 0
unreadable = set()
plain_update = al.update_labels
plain_get_photo = bc.get_photo
plain_work_out = al.work_out_labels
label_nearby_frames.al = al


def by_time(p):
    return p.parent.parent.name, p.stem


def update_labels(photos):
    """Photos can arrive late, and tracks only work in time order."""
    plain_update(sorted(photos, key=by_time))


def get_photo(day, stem):
    """Also finds a photo that stopped being a question while it was on your screen, so its answer still saves."""
    for p in list(al.scans):
        if p.stem == stem and p.parent.parent.name == day:
            return p
    return plain_get_photo(day, stem)


def work_out_labels(photos):
    return label_nearby_frames.add_labels(*plain_work_out(photos))


def count_answers():
    """How many labels were made by you or Claude."""
    return sum(d.get("by") != "auto" for _, d in list(al.labels.values()))


al.work_out_labels = work_out_labels
al.update_labels = update_labels  # label_with_yolo.py's own "use each answer right away" goes through this too
bc.get_photo = get_photo


@bc.app.before_request
def mark_page_used():
    global last_used
    if bc.request.path.startswith(("/save/", "/boxes/")):
        last_used = time.time()


def scan_new_photos(limit=None):
    todo = [p for p in bc.find_photos() if p not in al.scans and p not in unreadable][:limit]
    new = sum(not al.cache_file(p).exists() for p in todo)
    started = time.time()
    for p in todo:
        al.find_cats(p)
        if p not in al.scans:
            unreadable.add(p)
    if new:
        print(f"scanned {new} photos, {(time.time() - started) / new:.1f} s each", flush=True)
    return len(todo)


def refresh_labels():
    """Returns how long it took and whether some photos were still too new to use."""
    started = time.time()
    with al.lock:
        photos = list(al.scans)
        al.update_labels(photos)
        return time.time() - started, len(al.drop_newest(photos)) < len(photos)


def keep_running(program):
    """Starts another program, and starts it again when it stops."""
    while True:
        code = subprocess.run([sys.executable, "-m", f"server.{program}"]).returncode
        print(f"[{program}] ERROR: stopped with code {code}, starting again in 30 seconds", flush=True)
        time.sleep(30)


def curation_loop(too_new):
    waiting, next_refresh, next_log, had = too_new, 0, 0, count_answers()
    while True:
        try:
            pick_frames.pick_new_frames(limit=20)  # 3 frames a second come in, the best one of each second stays
            waiting = bool(scan_new_photos(limit=20)) or waiting
            now = time.time()
            if count_answers() != had and now - last_used > IN_USE:  # new answers also settle frames around them
                had = count_answers()
                label_nearby_frames.drop_open_questions()
            followed = label_nearby_frames.follow_cats()
            if followed:
                waiting = True
                print(f"followed the cat through {followed} frames: {len(label_nearby_frames.found)} labels where YOLO and Qwen "
                      f"agree, {len(label_nearby_frames.doubt)} unsure", flush=True)
            now = time.time()
            if waiting and now >= next_refresh and now - last_used > IN_USE:
                took, waiting = refresh_labels()
                next_refresh = time.time() + max(EVERY, 5 * took)  # slower when there are thousands of photos
                if took > 10:
                    print(f"refresh took {took:.0f} s", flush=True)
            if now >= next_log:
                next_log = now + 3600
                report_daily_labels.write_csv()
        except Exception as e:  # print it instead of silently stopping
            print(f"[loop] ERROR: {e!r}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    for program in ALSO_RUN:
        threading.Thread(target=keep_running, args=(program,), daemon=True).start()
    al.model, _ = bc.load_models()
    scan_new_photos()
    label_nearby_frames.load()
    _, too_new = refresh_labels()
    threading.Thread(target=curation_loop, args=(too_new,), daemon=True).start()
    print("Questions: open http://<server>:8002", flush=True)
    bc.app.run(host="0.0.0.0", port=8002, threaded=True)
