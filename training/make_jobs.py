"""Training queue of the benchmark: 41 detectors x 5 folds with the same settings."""

import json
from pathlib import Path

SETTINGS = dict(
    epochs=150,
    batch=4,
    imgsz=960,
    patience=30,
    optimizer="AdamW",
    lr0=0.001,
    seed=42,
    deterministic=True,
    fliplr=0.0,
    flipud=0.0,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
)
MODELS = [f"{family}{size}.pt" for family in ("yolo26", "yolo11", "yolov8", "yolo12") for size in "nsmlx"]
MODELS += [f"yolov10{size}.pt" for size in "nsmblx"]
MODELS += [f"yolov9{size}.pt" for size in "tsmce"]
MODELS += [f"yolov5{size}u.pt" for size in "nsmlx"]
MODELS += ["yolov3-tinyu.pt", "yolov3u.pt", "yolov3-sppu.pt", "rtdetr-l.pt", "rtdetr-x.pt"]

jobs = []
for model in MODELS:
    for fold in range(5):
        tag = Path(model).stem
        jobs.append(
            dict(
                id=f"B_extended__detect__{tag}__fold{fold}",
                protocol="B_extended",
                task="detect",
                model=model,
                tag=tag,
                fold=fold,
                train_args=SETTINGS,
            )
        )
Path(__file__).with_name("jobs.json").write_text(json.dumps(jobs, indent=1))
print(len(jobs), "jobs,", len(MODELS), "detectors")
