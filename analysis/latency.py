"""Forward-pass time (Ultralytics val, batch 4) and end-to-end time (batch 1: reading, five detectors, NMS and WBF)."""

import os, json, time, numpy as np

os.environ["WANDB_MODE"] = "disabled"
import cv2, torch
from ultralytics import YOLO
from fusion import fuse, TOP5
from paths import TRAINING as W, WORK as R

os.chdir(W / "weights_pretrained")

B = W / "runs" / "B_extended" / "detect"
out = {"forward": {}}


def fwd(w, S, f):
    return (
        YOLO(str(w))
        .val(
            data=str(W / "data" / f"fold{f}" / "detect" / "data.yaml"),
            split="test",
            imgsz=S,
            batch=4 if S < 1536 else 2,
            device=0,
            workers=2,
            project=str(R / "latency"),
            name="x",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        .speed["inference"]
    )


for S in (832, 896, 960, 1024, 1088):
    out["forward"][f"yolo26x_{S}"] = float(
        np.mean([fwd(B / f"fold{f}" / "yolo26x" / "weights" / "best.pt", S, f) for f in range(5)])
    )
for S in (1280, 1536):
    out["forward"][f"yolo26x_{S}"] = float(
        np.mean(
            [
                fwd(R / "runs" / f"fold{f}" / f"yolo26x_s42_i{S}" / "weights" / "best.pt", S, f)
                for f in range(5)
            ]
        )
    )
im = sorted((W / "data" / "fold0" / "detect" / "images" / "test").iterdir())
M = [YOLO(str(B / "fold0" / m / "weights" / "best.pt")) for m in TOP5]


def pred(net, x):
    b = net.predict(x, imgsz=960, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)[0].boxes
    return dict(
        xyxy=b.xyxy.cpu().numpy().astype(float),
        conf=b.conf.cpu().numpy().astype(float),
        cls=b.cls.cpu().numpy().astype(int),
    )


for _ in range(5):
    [pred(n, cv2.imread(str(im[0]))) for n in M]
T = []
for p in im * 3:
    t0 = time.perf_counter()
    x = cv2.imread(str(p))
    t1 = time.perf_counter()
    a = pred(M[0], x)
    t2 = time.perf_counter()
    L = [a] + [pred(n, x) for n in M[1:]]
    t3 = time.perf_counter()
    fuse(L, 0.75)
    t4 = time.perf_counter()
    T.append((t1 - t0, t2 - t1, t3 - t1, t4 - t3, t4 - t0, t2 - t0))
T = np.array(T) * 1000
k = ("read_image", "yolo26x_predict", "five_detectors_predict", "wbf", "total_ensemble", "total_yolo26x")
out["end_to_end_ms"] = {
    a: dict(
        mean=float(T[:, i].mean()), median=float(np.median(T[:, i])), p95=float(np.percentile(T[:, i], 95))
    )
    for i, a in enumerate(k)
}
out["n"] = len(T)
json.dump(out, open(R / "latency.json", "w"), indent=1)
print(json.dumps(out, indent=1))
