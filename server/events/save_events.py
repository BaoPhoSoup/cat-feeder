"""Listens to the broker and keeps every event from the camera in a database. run_data_curation.py keeps this running.

The broker only counts an event as delivered after it's in the database. The same event can come twice, and then the second one is ignored.
cats_now() reads the database: which cat is here, what is it doing, and when was it last seen? The charts and the phone messages use that.

The login is in broker.env in the project folder (not in Git).

    ~/venv/bin/python -m server.events.save_events     # writes cat_data/events.db
"""
import json
import os
import sqlite3
import time
from pathlib import Path

from server import REPO

DB = Path(os.environ.get("CAT_DATA", "/data/cat_data")) / "events.db"
LOGIN = Path(os.environ.get("BROKER_LOGIN", REPO / "broker.env"))
TOPIC = os.environ.get("CAT_TOPIC", "cats/events")
COLUMNS = ["n", "event", "time", "noticed", "visit", "cat", "sure", "why"]
CATS = "Belly", "Miso"
LOOK_BACK = 7 * 24 * 3600  # seconds. A cat that was away longer than this has no "last seen"


def open_database():
    db = sqlite3.connect(DB, timeout=20)
    db.execute("PRAGMA journal_mode = WAL")  # others can read while this program writes
    db.execute("CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY, event TEXT, time REAL, noticed REAL, visit INTEGER, cat TEXT, "
               "sure REAL, why TEXT, box TEXT, saved REAL)")
    db.execute("CREATE INDEX IF NOT EXISTS by_time ON events (time)")
    return db


def save(db, line):
    e = json.loads(line)
    row = [e.get(c) for c in COLUMNS] + [json.dumps(e.get("box")), time.time()]
    with db:
        db.execute(f"INSERT OR IGNORE INTO events ({', '.join(COLUMNS)}, box, saved) VALUES ({', '.join('?' * len(row))})", row)


def cats_now(db):
    """When the camera last gave a sign, and for each cat: is it here, what is it doing, when was it last seen."""
    visits, last_sign = {}, 0
    for event, t, noticed, visit, cat in db.execute("SELECT event, time, noticed, visit, cat FROM events WHERE time > ? ORDER BY n", [time.time() - LOOK_BACK]):
        last_sign = max(last_sign, noticed)
        if event == "camera started":  # it doesn't know the visits from before the restart anymore
            for v in visits.values():
                v["here"] = False
        if not visit:
            continue
        v = visits.setdefault(visit, {"name": None, "doing": "moving", "here": True, "seen": 0})
        v["seen"] = max(v["seen"], t)
        if event == "named":
            v["name"] = cat
        elif event == "left":
            v["here"] = False
        elif event in ("sat down", "lay down", "got up"):
            v["doing"] = {"sat down": "sitting", "lay down": "lying down", "got up": "moving"}[event]
    cats = {}
    for who in CATS:
        mine = [v for v in visits.values() if v["name"] == who]
        here = [v for v in mine if v["here"]]
        if mine:
            best = max(here or mine, key=lambda v: v["seen"])
            cats[who] = {"here": bool(here), "doing": best["doing"] if here else "away", "seen": last_sign if here else best["seen"]}
    return last_sign, cats, sum(v["here"] and not v["name"] for v in visits.values())


if __name__ == "__main__":
    import paho.mqtt.client as mqtt

    login = dict(line.split("=", 1) for line in LOGIN.read_text().split())
    db = open_database()

    def connected(broker, *_):
        print("[events] connected to the broker", flush=True)
        broker.subscribe(TOPIC, qos=1)

    def arrived(broker, _, message):
        try:
            save(db, message.payload)
        except ValueError as e:  # not an event. Any other error stops the program, and then the broker sends it again
            print(f"[events] ERROR: {e!r} in {message.payload[:200]}", flush=True)
        broker.ack(message.mid, message.qos)

    # clean_session=False: the broker keeps the events for us while this program is off
    broker = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"saves {TOPIC}", clean_session=False, manual_ack=True)
    broker.username_pw_set(login["BROKER_USER"], login["BROKER_PASSWORD"])
    broker.on_connect, broker.on_message = connected, arrived
    broker.connect(login["BROKER"], int(login.get("BROKER_PORT", 1883)), keepalive=20)
    broker.loop_forever()
