"""Every event goes out from here. publish() never waits.

1. Right away, from memory, to what listens on the Pi (listeners). It works without Wi-Fi and doesn't wait for the SD card.
2. Into events/<day>.jsonl. A thread sends that file line by line to the broker on the server, and remembers how far it got.
   Server off? It goes on later where it stopped. A line can arrive twice, so the database counts each number n once.

The login for the broker is in ~/cat_events/mqtt.json. Without that file nothing is sent, and the events wait on the Pi.
"""
import json
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from helpers import queue_frames

FOLDER = Path.home() / "Pictures" / "cat_data" / "events"  # one file per day, one line per event
SENT = FOLDER / "sent.json"  # how far the sender got: which day, and how many bytes of that file
LOGIN = Path.home() / "cat_events" / "mqtt.json"  # host, port, user and password
TOPIC = "cats/events"
listeners = []  # functions that get every event right away. They have to be quick
lock = threading.Lock()
last_n = 0


def publish(event):
    """event: {"event": "sat down", "time": when it happened, "noticed": when we knew, ...}. Gives it a number that no other event has."""
    global last_n
    with lock:  # the numbers in the file have to go up
        last_n = max(last_n + 1, int(time.time() * 1000))
        event = {"n": last_n, **event}
        queue_frames.add(FOLDER / time.strftime("%Y-%m-%d.jsonl"), (json.dumps(event) + "\n").encode())
    for tell in listeners:
        tell(event)


def happened(what, **more):
    """An event that is about now, like "camera started"."""
    publish({"event": what, "time": time.time(), "noticed": time.time(), **more})


def next_lines(day, at):
    """What isn't sent yet: whole lines only, and where they end."""
    days = sorted(f.stem for f in FOLDER.glob("20*.jsonl") if f.stem >= day)
    for d in days:
        with open(FOLDER / f"{d}.jsonl", "rb") as f:
            f.seek(at if d == day else 0)
            lines = [line for line in f if line.endswith(b"\n")]
            if lines:
                return d, lines
    return day, []


def send_loop():
    login = json.loads(LOGIN.read_text())
    broker = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sends {TOPIC}")
    broker.username_pw_set(login["user"], login["password"])
    broker.connect_async(login["host"], login["port"], keepalive=20)
    broker.loop_start()  # connects, and connects again when the server was away
    day, at = json.loads(SENT.read_text()) if SENT.exists() else ("", 0)
    while True:
        time.sleep(0.1)
        try:
            new_day, lines = next_lines(day, at)
            if not lines or not broker.is_connected():
                continue
            if new_day != day:
                day, at = new_day, 0
            for line in lines:
                sent = broker.publish(TOPIC, line, qos=1)
                if sent.rc:  # the connection just broke: try this line again later
                    break
                while not sent.is_published():  # until the broker says it has it
                    time.sleep(0.005)
                at += len(line)
            tmp = SENT.with_suffix(".tmp")
            tmp.write_text(json.dumps([day, at]))
            tmp.replace(SENT)
        except Exception as e:
            print(f"[events] ERROR: {e!r}", flush=True)
            time.sleep(5)


def start():
    if LOGIN.exists():
        threading.Thread(target=send_loop, daemon=True).start()
    else:
        print("[events] no login for the broker, so events stay on the Pi", flush=True)
