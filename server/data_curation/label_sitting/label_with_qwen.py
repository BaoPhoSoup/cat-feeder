"""Asks Qwen (the AI on the other computer) what each cat on the pages is doing: sitting, lying or standing.

Its words go to cat_data/sit/qwen_pose.json. They are only suggestions: your own answer always wins. label_by_hand.py runs this.
"""
import base64
import json
import time
import urllib.request
from pathlib import Path

import cv2

from server.data_curation.label_sitting import label_queue

QWEN = Path(__file__).with_name("qwen_url.txt").read_text().strip()  # address of the chat page of Qwen, not in Git
SAID = label_queue.SIT / "qwen_pose.json"
WAIT = label_queue.SIT / "qwen_wait"  # while this file exists, Qwen is left free for other work
QUESTION = ("Security camera crop of a brown tabby cat. What is the cat doing? sitting = upright, bottom on the floor, front legs straight, "
            "chest up. lying = belly on or close to the floor: stretched out, curled up, or crouched with the paws tucked under or the front "
            "legs bent. standing = on all four legs, also walking. Answer with one word: sitting, standing, lying or unclear.")
WORDS = {"sitting": "yes", "lying": "lying", "standing": "moving", "unclear": "unsure"}  # Qwen's word -> the answer on the pages


def ask_qwen(c):
    img = label_queue.load_picture(c)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h
    m = 0.12 * max(x2 - x1, y2 - y1) + 20
    cut = img[int(max(y1 - m, 0)):int(min(y2 + m, h)), int(max(x1 - m, 0)):int(min(x2 + m, w))]
    s = 448 / max(cut.shape[:2])
    cut = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    jpg = base64.b64encode(cv2.imencode(".jpg", cut, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
    body = {"model": "qwen3.5:4b", "temperature": 0, "max_tokens": 20, "reasoning_effort": "none", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpg}}, {"type": "text", "text": QUESTION}]}]}
    r = urllib.request.urlopen(urllib.request.Request(QWEN, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=90)
    if r.headers.get("X-Served-By") == "standby":
        raise OSError("a smaller model is standing in")
    return WORDS[json.load(r)["choices"][0]["message"]["content"].strip().lower().strip(".")]


def ask_loop():
    """Goes through the cats that Qwen hasn't seen yet. If it doesn't answer, wait and try again."""
    while True:
        said = json.loads(SAID.read_text()) if SAID.exists() else {}
        for c in label_queue.cats():
            if c["id"] in said:
                continue
            while WAIT.exists():
                time.sleep(20)
            try:
                said[c["id"]] = ask_qwen(c)
            except (OSError, KeyError, ValueError) as e:
                print(f"[qwen] {c['id']}: {e!r}"[:150], flush=True)
                time.sleep(30)
                continue
            tmp = SAID.with_suffix(".tmp")
            tmp.write_text(json.dumps(said))
            tmp.replace(SAID)
        time.sleep(60)
