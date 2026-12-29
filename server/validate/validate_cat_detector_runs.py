"""The 11 times a cat came into view in the ball session: when would each version have boxed it? Same moments as the camera's own looks, nearest saved photo.
    nice ~/venv/bin/python -m server.validate.validate_cat_detector_runs 3 4"""
import json,os,sys,time
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
torch.set_num_threads(2)
D=Path("/data/cat_data/runs/2026-12-28"); L=[json.loads(x) for x in open(D/"looks.jsonl")]
F=sorted(int(f.stem) for f in D.glob("*.jpg")); W=[json.loads(x) for x in open("/data/cat_data/sit/wide.jsonl")]
h=lambda t:time.strftime("%H:%M:%S",time.localtime(t))+f"{t%1:.2f}"[1:]
perch=lambda b:(b[2]<420 and b[3]<420) or (b[0]<20 and b[2]<80) or (1640<(b[0]+b[2])/2<1800 and 480<(b[1]+b[3])/2<620)  # the other cat in the window, the table edge, the person at the counter
S=["15:57:51","15:58:11","15:58:16","15:58:27","15:58:53","15:58:58","15:59:03","16:00:05","16:00:46","16:02:19","16:02:29"]
start=[next(w["t"] for w in W if h(w["t"]).startswith(s) and any(b[4]>=.25 and not perch(b) for b in w["boxes"])) for s in S]
CUT=float(os.environ.get("CUT",".5"))
M={v:YOLO(f"weights/yolo_cats_v{v}.pt") for v in sys.argv[1:]}
tiles=[]; good={v:0 for v in M}; good["live"]=0
for a in start:
    lk=[x for x in L if a-.35<=x["frame"]<=a+3]
    line={}; fb=next((x for x in lk if any(not perch(b) for b in x["boxes"])),None); line["live"]=round(fb["done"]-a,2) if fb else None
    for v,m in M.items():
        got=None
        for x in lk:
            f=min(F,key=lambda f:abs(f/1000-x["frame"])); 
            if abs(f/1000-x["frame"])>.4: continue
            img=cv2.imread(str(D/f"{f}.jpg")); H,WW=img.shape[:2]
            b=[b for b in m(img,imgsz=(384,640),conf=CUT,device="cpu",verbose=False)[0].boxes.data.tolist() if not perch([b[0]*2304/WW,b[1]*1296/H,b[2]*2304/WW,b[3]*1296/H])]
            if b and got is None:
                got=round(x["done"]-a,2)
                for q in b: cv2.rectangle(img,(int(q[0]),int(q[1])),(int(q[2]),int(q[3])),(0,220,255),max(2,WW//400))
                t=cv2.resize(img,(480,270)); cv2.putText(t,f"v{v} {h(a)[3:8]} +{got}s",(5,18),0,.55,(255,255,255),2); tiles.append((v,t))
        line[v]=got
    for k,g in line.items(): good[k]+=g is not None and g<=1.005
    # live, 15:57:51: the first box (after 0.19) is left out here, but it holds the cat AND the person behind it. Checked by eye, it counts: 6 of 11
    print(h(a),len(lk),"looks",line,flush=True)
print("within 1 second, of",len(start),good)
t=[x for v,x in tiles if v=="4"]
while len(t)%4: t.append(np.zeros_like(t[0]))
cv2.imwrite("/tmp/runs11.jpg",np.vstack([np.hstack(t[k:k+4]) for k in range(0,len(t),4)]),[1,80])
