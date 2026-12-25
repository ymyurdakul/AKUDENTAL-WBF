"""Inference of the trained detectors with Ultralytics val.

python infer.py dentex <gpu>   five ensemble members on DENTEX
python infer.py tta <gpu>      YOLO26x at four further input sizes
"""

import os, sys, json, time

os.environ["WANDB_MODE"] = "disabled"
from pathlib import Path
from ultralytics import YOLO

from paths import TRAINING as W, WORK as R

mode, g = sys.argv[1], int(sys.argv[2])
os.chdir(W / "weights_pretrained")
TOP5 = json.load(open(W / "val_ranking.json"))["detect"][:5]


def go(w, data, split, S, root, name):
    if (root / name / "predictions.json").exists():
        return
    t = time.time()
    r = YOLO(str(w)).val(
        data=str(data),
        split=split,
        imgsz=S,
        batch=4,
        device=g,
        workers=2,
        project=str(root),
        name=name,
        exist_ok=True,
        save_json=True,
        plots=False,
        verbose=False,
    )
    print(name, root.name, "map %.4f" % r.box.map, "%.0f s" % (time.time() - t), flush=True)


B = W / "runs" / "B_extended" / "detect"
if mode == "dentex":
    for f in range(5):
        for m in TOP5:
            go(
                B / f"fold{f}" / m / "weights" / "best.pt",
                R / "dentex_yolo" / "data.yaml",
                "test",
                960,
                R / "eval_dentex" / f"fold{f}",
                m,
            )
else:
    for f in range(5):
        for S in (832, 896, 1024, 1088):
            for sp in ("val", "test"):
                go(
                    B / f"fold{f}" / "yolo26x" / "weights" / "best.pt",
                    W / "data" / f"fold{f}" / "detect" / "data.yaml",
                    sp,
                    S,
                    R / "eval" / f"fold{f}",
                    f"yolo26x_tta{S}_{sp}",
                )
print("finished:", mode)
