"""Plays a recording of the camera through the models and find_events.py, at the moments the camera really looked. Which events come out?

The recording of 28 December is for building only: the rules were made with it. The score comes from the live camera, on days no model trained on.
It uses the models in versions.toml, or a sitting model you name. "sat down" pictures land in cat_data/tests/events_<day>.jpg to check by eye.

    ~/venv/bin/python -m server.validate.validate_events 2026-12-28 [sitting_v4]     # writes cat_data/tests/events_2026-12-28.jsonl
"""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # the processor only, so Qwen keeps running
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from server import DETECTOR, REPO, SITTING
from server.data_curation.label_sitting import label_queue as cf
from server.train import train_name_classifier as names

sys.path.insert(0, str(REPO / "edge"))
from helpers.find_events import CatEvents  # the same rules as on the camera

NEAR = 0.4  # seconds between a look and the nearest saved frame, at most

if __name__ == "__main__":
    torch.set_num_threads(4)
    day = sys.argv[1]
    detector, pose = YOLO(str(DETECTOR)), YOLO(str(REPO / f"weights/{sys.argv[2]}.pt") if len(sys.argv) > 2 else str(SITTING))
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    who = torch.load(cf.SIT / f"name_model_v{names.VERSION}.pt")
    folder = cf.DATA / "runs" / day
    frames = np.array(sorted(int(f.stem) for f in folder.glob("*.jpg")))
    cats, found, tiles, looks = CatEvents(), [], [], 0
    for line in (folder / "looks.jsonl").read_text().splitlines():
        at = json.loads(line)["frame"]
        f = frames[abs(frames - at * 1000).argmin()]
        if abs(f / 1000 - at) > NEAR:
            continue
        looks += 1
        img = cv2.imread(str(folder / f"{f}.jpg"))
        h, w = img.shape[:2]
        seen = []
        for box in detector(img, imgsz=(384, 640), conf=.5, device="cpu", verbose=False)[0].boxes.xyxy.tolist():
            cat = cf.cut_out_cat(img, [box[0] / w, box[1] / h, box[2] / w, box[3] / h], 224)
            says = {pose.names[k]: v for k, v in enumerate(pose(cat, imgsz=224, device="cpu", verbose=False)[0].probs.data.tolist())}
            belly = None
            if max(says, key=says.get) != "moving":  # the camera only asks for a name when a cat sits or lies down
                with torch.no_grad():
                    belly = names.belly_score(who, dino(names.brighten(cat)[None].float())[0]).item()
            seen.append((box, says, belly))
        for e in cats.look(at, seen):
            found.append(e)
            print(time.strftime("%I:%M:%S %p", time.localtime(e["time"])), e["cat"] or "a cat", e["event"], e["sure"] or "", flush=True)
            if e["event"] == "sat down":
                x1, y1, x2, y2 = e["box"]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 6)
                tile = cv2.resize(img, (640, 360))
                cv2.putText(tile, f"{time.strftime('%I:%M:%S', time.localtime(at))} {e['cat'] or 'a cat'} {e['sure']}", (8, 26), 0, .8, (255, 255, 255), 2)
                tiles.append(tile)
    out = cf.DATA / "tests" / f"events_{day}"
    out.with_suffix(".jsonl").write_text("".join(json.dumps(e) + "\n" for e in found))
    tiles += [np.zeros((360, 640, 3), np.uint8)] * (-len(tiles) % 3)
    if tiles:
        cv2.imwrite(f"{out}.jpg", np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]))
    print(looks, "looks,", len(found), "events", flush=True)
