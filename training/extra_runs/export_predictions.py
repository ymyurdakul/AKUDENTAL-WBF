"""Export the validation and test predictions of the finished additional runs: python export_predictions.py <gpu>"""

import os, sys, json, glob, time

os.environ["WANDB_MODE"] = "disabled"
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
W, R = ROOT / "training", ROOT / "work"
g = int(sys.argv[1])
os.chdir(W / "weights_pretrained")
n = 0
worst = 0
for p in sorted(glob.glob(str(R / "status" / "*.json"))):
    s = json.load(open(p))
    if s["state"] != "done":
        continue
    j = s["job"]
    f = j["fold"]
    for sp in ("val", "test"):
        o = R / "eval" / f"fold{f}" / f"{j['tag']}_{sp}"
        if (o / "predictions.json").exists():
            continue
        r = YOLO(s["best"]).val(
            data=str(W / "data" / f"fold{f}" / "detect" / "data.yaml"),
            split=sp,
            imgsz=j["train_args"]["imgsz"],
            batch=4,
            device=g,
            workers=2,
            project=str(R / "eval" / f"fold{f}"),
            name=f"{j['tag']}_{sp}",
            exist_ok=True,
            save_json=True,
            plots=False,
            verbose=False,
        )
        worst = max(worst, abs(r.box.map - s["results"][sp]["map"]))
        n += 1
print("exported:", n, "largest difference from the value at the end of training: %.5f" % worst)
