"""The models on the camera. versions.toml says which version of each one is in use."""
import tomllib
from pathlib import Path

REPO = Path(__file__).parents[2]
WEIGHTS = REPO / "weights"
IN_USE = tomllib.loads((REPO / "versions.toml").read_text())
