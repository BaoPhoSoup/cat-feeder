"""Graph training vs test data loss per epoch, to spot overfitting.

    uv run old/plot_loss.py [run name, default belly_vs_miso]

Saves runs/classify/runs/<name>/loss.png.
Both lines going down = still learning. Train down but test data going up = overfitting.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no screen needed, just save the picture
import matplotlib.pyplot as plt

run = Path("runs/classify/runs") / (sys.argv[1] if len(sys.argv) > 1 else "belly_vs_miso")
rows = list(csv.DictReader(open(run / "results.csv")))
epochs = [int(r["epoch"]) for r in rows]

plt.plot(epochs, [float(r["train/loss"]) for r in rows], "o-", label="training")
plt.plot(epochs, [float(r["val/loss"]) for r in rows], "o-", label="test data")
plt.xlabel("epoch")
plt.ylabel("loss (lower = fewer / less confident mistakes)")
plt.xticks(epochs)
plt.title(f"{run.name}: training vs test data loss")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(run / "loss.png", dpi=120, bbox_inches="tight")
print(f"Saved {run / 'loss.png'}")
