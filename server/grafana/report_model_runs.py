"""Shows how the training runs are going and what the cats are doing, as plain numbers Prometheus can read. Grafana draws them.

Its name has no "train" in it, because Qwen pauses for every script that does.

    python3 -m server.grafana.report_model_runs     # then open http://<server>:9110/metrics
"""
import csv
import glob
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from server import REPO
from server.grafana.report_events import read_events

RUNS = {"find the cat": str(REPO / "runs/yolo_cats/*/results.csv"),
        "sitting, lying down or moving": "/data/cat_data/sit/runs/*/*/results.csv",
        "Belly or Miso": "/data/cat_data/sit/runs_names/*/results.csv"}
SHOW = 24 * 3600  # a run stays on the page for a day after its last round
SCORES = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall", "metrics/mAP50(B)": "mAP50"}


def read_runs():
    out = []
    for model, where in RUNS.items():
        for f in map(Path, glob.glob(where)):
            age = time.time() - f.stat().st_mtime
            rows = list(csv.DictReader(f.open())) if age < SHOW else []
            if not rows:
                continue
            last = {k.strip(): float(v) for k, v in rows[-1].items()}
            tag = f'model="{model}",run="{f.parent.parent.name}/{f.parent.name}"'
            out += [f"cat_training_round{{{tag}}} {last['epoch']:.0f}", f"cat_training_last_round_seconds_ago{{{tag}}} {age:.0f}"]
            out += [f'cat_training_loss{{{tag},loss="{k[6:]}"}} {v}' for k, v in last.items() if k.startswith("train/")]
            out += [f'cat_training_score{{{tag},score="{n}"}} {last[k]}' for k, n in SCORES.items() if k in last]
    return "\n".join(sorted(out)) + "\n"


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.path == "/metrics"
        body = (read_runs() + "\n".join(read_events()) + "\n").encode() if ok else b"Go to /metrics\n"
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("", 9110), Page).serve_forever()
