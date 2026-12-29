"""Turns what the models see into events: arrived, sat down, lay down, got up, left. No model in here, only rules.

One look can be wrong, so a cat has to keep doing something before it counts. A look that isn't sure changes nothing.
Everything that wants to react to a cat (food, Grafana) reads these events and never asks the models.
"""
from helpers.check_moving_cat import overlap

SURE = 0.8  # a look less sure than this says nothing about what the cat is doing
HOLD, LOOKS = 2, 3  # seconds and looks. The owner chose 2 seconds: sitting down and jumping up again doesn't count
PAUSE = 4  # seconds without seeing the cat: start counting again, and ask for the name again. If another cat showed up meanwhile, it walked there
SAME_SPOT = 0.3  # boxes overlapping this much = the same cat
ARRIVED, GONE = 2, 60  # looks before a new cat counts, and seconds without it before it left
NAME_SURE, PICTURES = 0.8, 3  # the average of this many pictures has to be this sure, or the cat gets no name
PERCH = 340, 400  # pixels: the window perch is the top left corner of the picture, up to here. Take this out when the camera moves
SAYS = {"sitting": "sat down", "lying_down": "lay down", "moving": "got up"}


def on_perch(box):
    """The owner wants no events from there (29 December): half behind a blanket, only 1 of 9 "sat down" was clearly right."""
    return (box[0] + box[2]) / 2 < PERCH[0] and (box[1] + box[3]) / 2 < PERCH[1]


class CatEvents:
    def __init__(self):
        self.cats = []

    def look(self, now, seen):
        """seen: [(box, {"sitting": 0.9, ...}, how sure it is Belly, 0 to 1, or None)]. Gives the new events."""
        events = []

        def add(cat, what, since, sure=None):
            if on_perch(cat["box"]):
                return
            events.append({"n": int(now * 1000) + len(events), "event": what, "time": since, "noticed": now, "cat": self.name(cat),
                           "sure": sure, "box": [int(v) for v in cat["box"]]})
        free = list(self.cats)
        for box, says, belly in seen:
            cat = max(free, key=lambda c: overlap(c["box"], box), default=None)
            if cat and overlap(cat["box"], box) >= SAME_SPOT:
                free.remove(cat)
            else:
                cat = {"looks": 0, "first": now, "here": False, "doing": None, "maybe": None, "belly": []}
                self.cats.append(cat)
            if now - cat.get("seen", now) > PAUSE:
                cat.update(maybe=None, belly=[])
            cat.update(box=box, seen=now, looks=cat["looks"] + 1)
            if belly is not None:
                cat["belly"].append(belly)
            doing = max(says, key=says.get)
            if says[doing] < SURE:
                continue
            if cat["maybe"] != doing:
                cat.update(maybe=doing, since=now, times=0, total=0)
            cat["times"] += 1
            cat["total"] += says[doing]
        for cat in list(self.cats):
            if not cat["here"] and cat["looks"] >= ARRIVED:
                before = next((c for c in self.cats if c["here"] and c["seen"] < cat["first"]), None)  # gone from its spot since this cat is here
                if not before:
                    cat["here"] = True
                    add(cat, "arrived", cat["first"])
                elif now - before["seen"] > PAUSE:  # still gone, so it's the same cat: it walked here
                    cat["here"] = True
                    self.cats.remove(before)
                    if before["doing"] in ("sitting", "lying_down"):
                        add(before, "got up", before["seen"])
            doing = cat["maybe"]
            if cat["here"] and doing and doing != cat["doing"] and cat["times"] >= LOOKS and cat["seen"] - cat["since"] >= HOLD:
                if doing != "moving" or cat["doing"]:
                    add(cat, SAYS[doing], cat["since"], round(cat["total"] / cat["times"], 2))
                cat["doing"] = doing
            if now - cat["seen"] > (GONE if cat["here"] else PAUSE) and cat in self.cats:
                self.cats.remove(cat)
                if cat["here"]:
                    add(cat, "left", cat["seen"])
        return events

    @staticmethod
    def name(cat):
        """Belly, Miso, or None when it isn't sure."""
        if len(cat["belly"]) < PICTURES:
            return None
        belly = sum(cat["belly"]) / len(cat["belly"])
        return "Belly" if belly >= NAME_SURE else "Miso" if 1 - belly >= NAME_SURE else None
