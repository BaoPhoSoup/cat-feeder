"""Labels new cats without you: what is the cat doing? sit_page.py starts this when new cats come in. For Belly or Miso, see spread_names.py.

The sitting model and Qwen both say sitting, lying down or moving. The same answer = the label.
On 790 checked cats they agreed on 653, and 639 of those were right (sitting: 134 of 139).
Everything else is "ask" and waits for you on /lying?doubt. Your own answers always win.
Only training cats. The test cats keep labels by hand, or the models would check their own answers.

Off since 29 December (ALONE = False): crouching doesn't count as lying down anymore, and version 2 and Qwen still think it does.
Until version 3 is trained, every new cat is "ask".

    ~/venv/bin/python auto_labels.py     # cat_data/sit/auto.json
"""
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # before torch: only opening the graphics card already pauses Qwen

import cat_folders as cf

AUTO = cf.SIT / "auto.json"
POSE = cf.SIT / "pose_model.pt"
KINDS = {"sitting": "yes", "lying_down": "lying", "moving": "moving"}
SURE = 0.8
ALONE = False  # True = label new cats without you


def scores(model, img):
    p = model(img, imgsz=224, device="cpu", verbose=False)[0].probs.data.tolist()
    return {model.names[i].removeprefix("cat_"): v for i, v in enumerate(p)}


def doing(p, qwen):
    """p = the sitting model's scores. Both have to say the same."""
    best = max(p, key=p.get)
    return KINDS[best] if p[best] >= SURE and KINDS[best] == qwen else "ask"


def main():
    yours, qwen, auto = cf.load("your_sitting.json"), cf.load("qwen_pose.json"), cf.load("auto.json")
    left = [c for c in cf.cats() if c["group"] == "training" and c["id"] not in auto and c["id"] not in yours and c["id"] in qwen]
    if not left or not POSE.exists():
        return
    if not ALONE:
        auto |= {c["id"]: {"pose": "ask"} for c in left}
        AUTO.write_text(json.dumps(auto, indent=1))
        print(f"[auto] {len(left)} new cats, all to ask you", flush=True)
        return
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    pose = YOLO(POSE)
    for c in left:
        kind = doing(scores(pose, cf.whole_cat(cf.picture(c), c["box"], 224)), qwen[c["id"]])
        auto[c["id"]] = {"pose": kind}
        tmp = AUTO.with_suffix(".tmp")
        tmp.write_text(json.dumps(auto, indent=1))
        tmp.replace(AUTO)
    print(f"[auto] {len(left)} new cats, {sum(auto[c['id']]['pose'] == 'ask' for c in left)} to ask you", flush=True)


if __name__ == "__main__":
    main()
