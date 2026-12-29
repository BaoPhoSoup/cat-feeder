"""Sitting model and name model -> NCNN, on the processor only. Plus 24 test photos with the answers the originals give."""
import json, random, shutil, os
import torch, numpy as np, cv2, pnnx
from pathlib import Path
from ultralytics import YOLO
from server import SITTING
from server.data_curation.label_sitting import label_queue as cf
from server.train import train_name_classifier as tn
torch.set_num_threads(4)
out = Path("/tmp/speed"); shutil.rmtree(out, ignore_errors=True); out.mkdir()
shutil.copy(SITTING, out / "sitting.pt")
YOLO(str(out / "sitting.pt")).export(format="ncnn", imgsz=224, device="cpu")
pose = YOLO(str(out / "sitting.pt"))

dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
with torch.no_grad():
    pe = dino.interpolate_pos_encoding(torch.zeros(1, 257, 384), 224, 224).clone()
dino.pos_embed = torch.nn.Parameter(pe); dino.interpolate_pos_encoding = lambda x, w, h: dino.pos_embed
m = torch.load(cf.SIT / f"name_model_v{tn.VERSION}.pt")

class Name(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.d = dino
        s.l = torch.nn.Linear(384, 1)
        s.l.weight.data = (m["a"] / m["std"])[None]; s.l.bias.data = m["b"] - (m["mean"] / m["std"] * m["a"]).sum()
    def forward(s, x):
        x = s.d.patch_embed(x)
        x = torch.cat((s.d.cls_token, x), 1) + s.d.pos_embed
        for b in s.d.blocks: x = b(x)
        return torch.sigmoid(s.l(s.d.norm(x)[:, 0]))
net = Name().eval()
cats = [c for c in json.loads((cf.SIT / f"name_scores_v{tn.VERSION}.json").read_text())]
random.Random(1).shuffle(cats)
pick = [c for w in ("belly", "miso") for c in [c for c in cats if c["who"] == w][:12]]
rows = []
(out / "photos").mkdir()
with torch.no_grad():
    for k, c in enumerate(pick):
        img = cf.load_picture(c); cv2.imwrite(str(out / f"photos/{k}.png"), img)
        crop = cf.cut_out_cat(img, c["box"], 224)
        x = tn.brighten(crop)[None].float()
        a, b = net(x).item(), tn.belly_score(m, dino(x)[0]).item()
        assert abs(a - b) < 1e-3, (a, b)
        rows.append({"photo": f"{k}.png", "box": c["box"], "who": c["who"], "belly": a, "pose": pose(crop, imgsz=224, device="cpu", verbose=False)[0].probs.data.tolist()})
(out / "answers.json").write_text(json.dumps({"names": pose.names, "cats": rows}))
os.makedirs(out / "name"); os.chdir(out / "name")
pnnx.export(net, "name.pt", torch.zeros(1, 3, 224, 224))
print("OK", os.listdir("."), os.listdir(out))
