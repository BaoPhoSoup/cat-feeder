"""Sends a message to the owner's phone when something is wrong. run_data_curation.py keeps this running.

Only two messages: the camera is off, or a cat hasn't been seen for a day. They go through the free app ntfy and its public server, so never put
photos or addresses in them. The channel has a long random name. It's NTFY_TOPIC in broker.env (not in Git).

    ~/venv/bin/python -m server.events.send_messages [test]     # test = send one test message now
"""
import sys
import time
import urllib.request

from server.events import save_events

CAMERA_OFF = 15 * 60  # seconds without a sign. The camera gives one every 5 minutes
NOT_SEEN = 24 * 3600  # seconds


def send(text):
    login = dict(line.split("=", 1) for line in save_events.LOGIN.read_text().split())
    urllib.request.urlopen(f"https://ntfy.sh/{login['NTFY_TOPIC']}", text.encode(), timeout=20)


def what_to_say(now, last_sign, cats, told):
    """told: {text: when we last sent it}. Each problem gives one message, and a missing cat one a day."""
    camera = f"The camera has been off for {CAMERA_OFF // 60} minutes"
    if now - last_sign > CAMERA_OFF:
        return [camera] if told.get(camera, 0) < last_sign else []  # with the camera off we can't say anything about the cats
    missing = [f"{who} hasn't been seen for {NOT_SEEN // 3600} hours" for who, c in cats.items() if now - c["seen"] > NOT_SEEN]
    return [text for text in missing if now - told.get(text, 0) > 24 * 3600]


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        send("Test from the cat camera")
        sys.exit()
    db = save_events.open_database()
    db.execute("CREATE TABLE IF NOT EXISTS messages (time REAL, text TEXT)")
    while True:
        last_sign, cats, _ = save_events.cats_now(db)
        told = dict(db.execute("SELECT text, max(time) FROM messages GROUP BY text"))
        for text in what_to_say(time.time(), last_sign, cats, told) if last_sign else []:
            send(text)
            with db:
                db.execute("INSERT INTO messages VALUES (?, ?)", [time.time(), text])
            print(f"[messages] {text}", flush=True)
        time.sleep(60)
