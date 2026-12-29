"""Runs on the server: the training loop. Start everything from the project folder, like: python -m server.data_curation.run_data_curation"""
import tomllib
from pathlib import Path

REPO = Path(__file__).parents[1]
IN_USE = tomllib.loads((REPO / "versions.toml").read_text())
DETECTOR = REPO / f"weights/{IN_USE['cat_detector']}.pt"
SITTING = REPO / f"weights/{IN_USE['sitting_classifier']}.pt"
