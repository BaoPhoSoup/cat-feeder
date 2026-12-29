"""Pretends to be the feeder: decides about food when a cat sits, and writes it down as an event. There is no motor yet.

A cat gets a portion when it sat down, we know who it is, and it's its turn. The real motor later goes where "food" is published.
"""
import json
import queue
import threading
import time

from helpers import send_events

BETWEEN = 10 * 60  # seconds between two portions for the same cat
MOST = 10  # portions a day for each cat
NAME_WITHIN = 10  # seconds after noticing the sit. Still no name = no food
heard = queue.Queue()


class Feeder:
    def __init__(self, before=()):
        """before: older events. The portions in there count, so a restart never gives extra food."""
        self.portions = [(e["time"], e["cat"]) for e in before if e["event"] == "food"]
        self.waiting = {}  # visit: when the cat that sits there has to have a name

    def hear(self, event, now):
        """Gives the decisions: [(food or no food, visit, cat, why)]."""
        out, visit = [], event.get("visit")
        if event["event"] in ("sat down", "named") and event["cat"] and (event["event"] == "sat down" or visit in self.waiting):
            self.waiting.pop(visit, None)
            out.append(self.decide(visit, event["cat"], now))
        elif event["event"] == "sat down":
            self.waiting[visit] = now + NAME_WITHIN
        elif event["event"] in ("got up", "lay down", "left") and self.waiting.pop(visit, None):
            out.append(("no food", visit, None, "stopped sitting before we knew who it is"))
        return out + self.too_late(now)

    def too_late(self, now):
        late = [visit for visit, until in self.waiting.items() if now > until]
        for visit in late:
            del self.waiting[visit]
        return [("no food", visit, None, f"no name within {NAME_WITHIN} seconds") for visit in late]

    def decide(self, visit, cat, now):
        times = [t for t, who in self.portions if who == cat]
        today = [t for t in times if time.localtime(t)[:3] == time.localtime(now)[:3]]
        if times and now - max(times) < BETWEEN:
            return "no food", visit, cat, f"had food less than {BETWEEN // 60} minutes ago"
        if len(today) >= MOST:
            return "no food", visit, cat, f"had {MOST} portions today"
        self.portions.append((now, cat))
        return "food", visit, cat, None


def feeder_loop():
    before = [json.loads(line) for f in sorted(send_events.FOLDER.glob("20*.jsonl"))[-2:] for line in f.read_text().splitlines()]
    feeder = Feeder(before)
    while True:
        try:
            decisions = feeder.hear(heard.get(timeout=1), time.time())
        except queue.Empty:
            decisions = feeder.too_late(time.time())
        for what, visit, cat, why in decisions:
            send_events.happened(what, visit=visit, cat=cat, why=why, pretend=True)


def start():
    send_events.listeners.append(heard.put)
    threading.Thread(target=feeder_loop, daemon=True).start()
