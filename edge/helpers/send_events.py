"""Every event goes out from here. publish() never waits, and nothing in here waits for the SD card.

1. Right away, from memory, to what listens on the Pi (listeners) and to the broker on the server. Server off? They wait in line.
2. Into events/<day>.jsonl. After a restart the events that weren't sent yet come from there. An event can arrive twice, so the database counts
   each number n once.

The login for the broker is in ~/cat_events/mqtt.json. Without that file nothing is sent, and the events wait on the Pi.
"""
import json
import queue
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from helpers import queue_frames

FOLDER = Path.home() / "Pictures" / "cat_data" / "events"  # one file per day, one line per event
SENT = FOLDER / "sent.txt"  # the number of the last event that the broker has
LOGIN = Path.home() / "cat_events" / "mqtt.json"  # host, port, user and password
TOPIC = "cats/events"
listeners = []  # functions that get every event right away. They have to be quick
to_send = queue.Queue()  # events waiting for the broker
lock = threading.Lock()
last_n = 0


def publish(event):
    """event: {"event": "sat down", "time": when it happened, "noticed": when we knew, ...}. Gives it a number that no other event has."""
    global last_n
    with lock:  # the numbers in the file have to go up
        last_n = max(last_n + 1, int(time.time() * 1000))
        event = {"n": last_n, **event}
        to_send.put(event)
        for tell in listeners:
            tell(event)
        queue_frames.add(FOLDER / time.strftime("%Y-%m-%d.jsonl"), (json.dumps(event) + "\n").encode())


def happened(what, **more):
    """An event that is about now, like "camera started"."""
    publish({"event": what, "time": time.time(), "noticed": time.time(), **more})


def read_events(from_day=""):
    """The events in the files. After a power cut a line can be broken, and that one is skipped."""
    events = []
    for line in [line for f in sorted(FOLDER.glob("20*.jsonl")) if f.stem >= from_day for line in f.read_text(errors="replace").splitlines()]:
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    return events


def not_sent_yet():
    """The events from before the restart that the broker doesn't have."""
    text = SENT.read_text(errors="replace") if SENT.exists() else ""
    last = int(text) if text.isdigit() else 0
    first_day = time.strftime("%Y-%m-%d", time.localtime(last / 1000))  # n is the time in milliseconds
    return [e for e in read_events(first_day) if e.get("n", 0) > last]


def send_loop(broker):
    while True:
        event = to_send.get()
        sent = None
        while not sent or sent.rc:  # no connection: try again until it's back
            time.sleep(0 if broker.is_connected() else 0.5)
            sent = broker.publish(TOPIC, json.dumps(event), qos=1) if broker.is_connected() else None
        while not sent.is_published():  # until the broker says it has it
            time.sleep(0.005)
        try:
            queue_frames.add(SENT, str(event["n"]).encode())
        except queue.Full:  # then this one is sent again after a restart
            pass


def start():
    """Before the first event."""
    if not LOGIN.exists():
        return print("[events] no login for the broker, so events stay on the Pi", flush=True)
    login = json.loads(LOGIN.read_text())
    for event in not_sent_yet():
        to_send.put(event)
    broker = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sends {TOPIC}")
    broker.username_pw_set(login["user"], login["password"])
    broker.reconnect_delay_set(1, 10)  # seconds
    broker.connect_async(login["host"], login["port"], keepalive=20)
    broker.loop_start()  # connects, and connects again when the server was away
    threading.Thread(target=send_loop, args=[broker], daemon=True).start()
