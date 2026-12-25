"""Additional runs. Same settings as the main benchmark; only the seed or the input size changes."""

import json
from pathlib import Path

B = dict(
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
jobs = []


def add(model, fold, seed=42, imgsz=960, note="", **kw):
    tag = f"{model}_s{seed}_i{imgsz}"
    jobs.append(
        dict(
            id=f"{tag}__fold{fold}",
            model=model,
            tag=tag,
            fold=fold,
            note=note,
            train_args=dict(B, seed=seed, imgsz=imgsz, **kw),
        )
    )


add("yolo26x", 0, 42, note="repeat of the main run")
for s in (1, 2, 3, 4):
    for f in range(5):
        add("yolo26x", f, s, note="same-architecture ensemble")
for f in range(5):
    add("yolo26x", f, 42, 1280, note="larger input size")
for s in (1, 2):
    for m in ("yolov8l", "yolo26l", "yolo11x", "yolo11l"):
        for f in range(5):
            add(m, f, s, note="seed repetition of an ensemble member")
for f in range(5):
    add("yolo26x", f, 42, 1536, note="larger input size; batch 2 because of 24 GB memory", batch=2)
Path(__file__).with_name("jobs.json").write_text(json.dumps(jobs, indent=1))
print(len(jobs), "jobs")
