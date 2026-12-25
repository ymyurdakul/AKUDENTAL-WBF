"""Apply the five-detector ensemble to panoramic radiographs.

    python predict.py image.png --weights weights/fold0 --save out/

Download and extract a weights file of the release first. Prints one line per object:
image, class, confidence, x1, y1, x2, y2. For research use only.
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from fusion import TOP5, fuse


def detect(net, image):
    b = net.predict(image, imgsz=960, conf=0.001, iou=0.7, max_det=300, verbose=False)[0].boxes
    return dict(
        xyxy=b.xyxy.cpu().numpy().astype(float),
        conf=b.conf.cpu().numpy().astype(float),
        cls=b.cls.cpu().numpy().astype(int),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", required=True, help="folder with the weights of the five detectors of one fold")
    ap.add_argument("--conf", type=float, default=0.40, help="confidence threshold (article: 0.40)")
    ap.add_argument("--save", help="folder for images with the boxes drawn")
    o = ap.parse_args()
    nets = [YOLO(str(Path(o.weights) / f"{m}.pt")) for m in TOP5]
    names = nets[0].names
    for path in o.images:
        image = cv2.imread(path)
        if image is None:
            sys.exit(f"Cannot read {path}")
        p = fuse([detect(n, image) for n in nets], 0.75)
        for box, conf, cls in zip(p["xyxy"], p["conf"], p["cls"]):
            if conf < o.conf:
                continue
            x1, y1, x2, y2 = (round(float(v)) for v in box)
            print(f"{Path(path).name},{names[int(cls)]},{conf:.3f},{x1},{y1},{x2},{y2}")
            if o.save:
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 3)
                cv2.putText(image, names[int(cls)], (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if o.save:
            Path(o.save).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(o.save) / Path(path).name), image)


if __name__ == "__main__":
    main()
