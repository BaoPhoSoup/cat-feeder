"""The queue between the camera and the SD card. Files wait in memory, because the card sometimes freezes for many seconds."""
import queue
import shutil
import threading
from pathlib import Path

MIN_FREE = 1.5e9  # bytes: stop saving when the SD card has less left
to_write = queue.Queue(maxsize=300)  # files waiting in memory for the SD card: about 200 MB at most


def add(f, data):
    """Puts a file in line. Never waits. When the queue is full it raises queue.Full."""
    to_write.put_nowait((f, data))


def write_to_card_loop():
    """The only one that writes to the SD card. The card sometimes freezes for many seconds, and nothing else may wait for it."""
    while True:
        f, data = to_write.get()
        try:
            if shutil.disk_usage(Path.home()).free < MIN_FREE:
                raise OSError("SD card almost full, file not saved")
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "ab" if f.suffix == ".jsonl" else "wb") as out:  # the log grows, a photo is one file
                out.write(data)
        except Exception as e:
            print(f"[write] ERROR: {e!r}", flush=True)


def start():
    threading.Thread(target=write_to_card_loop, daemon=True).start()
