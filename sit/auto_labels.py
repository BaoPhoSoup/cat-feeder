"""Labels new cats without you: what is the cat doing? sit_page.py starts this when new cats come in. For Belly or Miso, see spread_names.py.

The sitting model and Qwen both say sitting or moving. The same answer = the label.
On the 426 cats of 28 December, a day the sitting model never saw: sitting 34 of 36 right, moving 271 of 271.
Lying down always waits for you: only 28 of 36 were right, because Qwen counts crouching as lying down. Asking Qwen about
crouching separately made it worse at everything, so it still gets the old question.
Everything else is "ask" and waits for you on /lying?doubt. Your own answers always win.
Only training cats. The test cats keep labels by hand, or the models would check their own answers.

ALONE = False turns it off: then every new cat is "ask". The guess of the sitting model also decides the order on the page:
sitting and lying down first, because those are the ones we need.

    ~/venv/bin/python auto_labels.py     # cat_data/sit/auto.json
"""
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # before torch: only opening the graphics card already pauses Qwen

import cat_folders as cf

AUTO = cf.SIT / "auto.json"
POSE = cf.SIT / "runs/pose_v3/all/weights/last.pt"
KINDS = {"sitting": "yes", "lying_down": "lying", "moving": "moving"}
SURE = 0.8
ALONE = True  # True = label new cats without you


def scores(model, img):
    p = model(img, imgsz=224, device="cpu", verbose=False)[0].probs.data.tolist()
    return {model.names[i].removeprefix("cat_"): v for i, v in enumerate(p)}


def doing(p, qwen):
    """p = the sitting model's scores. Both have to say the same, and it can't be lying down."""
    best = max(p, key=p.get)
    return KINDS[best] if p[best] >= SURE and KINDS[best] == qwen != "lying" else "ask"


def main():
    yours, qwen, auto = cf.load("your_sitting.json"), cf.load("qwen_pose.json"), cf.load("auto.json")
    left = [c for c in cf.cats() if c["group"] == "training" and c["id"] not in auto and c["id"] not in yours and (c["id"] in qwen or not ALONE)]
    if not left or not POSE.exists():
        return
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    pose = YOLO(POSE)
    for c in left:
        p = scores(pose, cf.whole_cat(cf.picture(c), c["box"], 224))
        auto[c["id"]] = {"pose": doing(p, qwen[c["id"]]) if ALONE else "ask", "moving": round(p["moving"], 2)}
        tmp = AUTO.with_suffix(".tmp")
        tmp.write_text(json.dumps(auto, indent=1))
        tmp.replace(AUTO)
    print(f"[auto] {len(left)} new cats, {sum(auto[c['id']]['pose'] == 'ask' for c in left)} to ask you", flush=True)


if __name__ == "__main__":
    main()
