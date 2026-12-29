"""The models on the camera. versions.toml says which version of each one is in use."""
import tomllib
from pathlib import Path

import ncnn
import numpy as np

REPO = Path(__file__).parents[2]
WEIGHTS = REPO / "weights"
IN_USE = tomllib.loads((REPO / "versions.toml").read_text())


def load_small_model(name):
    """A model made by server/train/export_to_edge.py. Give it a cut out cat as red, green and blue numbers, and it gives its answers."""
    net = ncnn.Net()
    net.opt.num_threads = 2  # faster than 4 next to the camera. The sitting model takes 8 ms this way, and 90 ms through ultralytics
    net.load_param(str(WEIGHTS / f"{name}_ncnn_model/model.ncnn.param"))
    net.load_model(str(WEIGHTS / f"{name}_ncnn_model/model.ncnn.bin"))

    def ask(x):
        x = np.ascontiguousarray(x.transpose(2, 0, 1), np.float32)  # ncnn reads from this, so it has to stay until the answer is there
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x))
        return np.array(ex.extract("out0")[1]).flatten().tolist()
    return ask
