"""Convert the DENTEX quadrant-enumeration subset (634 radiographs) to the class order of AKUDENTAL.

Extract the DENTEX training data to work/dentex/ first (work/dentex/training_data/quadrant_enumeration/).
"""

import json, collections, numpy as np, yaml
from pathlib import Path
from paths import AKUDENTAL, WORK

D = WORK / "dentex" / "training_data" / "quadrant_enumeration"
O = WORK / "dentex_yolo"
from PIL import Image

d = json.load(open(D / "train_quadrant_enumeration.json"))
im = {i["id"]: i for i in d["images"]}
q = {c["id"]: int(c["name"]) for c in d["categories_1"]}
t = {c["id"]: int(c["name"]) for c in d["categories_2"]}
fdi = [a * 10 + b for a in (1, 2, 3, 4) for b in range(1, 9)]
idx = {f: i for i, f in enumerate(fdi)}
by = collections.defaultdict(list)
pos = collections.defaultdict(list)
bad = 0
for a in d["annotations"]:
    I = im[a["image_id"]]
    x, y, w, h = a["bbox"]
    f = q[a["category_id_1"]] * 10 + t[a["category_id_2"]]
    x2, y2 = min(x + w, I["width"]), min(y + h, I["height"])
    x, y = max(x, 0), max(y, 0)
    if x2 - x < 2 or y2 - y < 2:
        bad += 1
        continue
    by[a["image_id"]].append(
        (
            idx[f],
            (
                (x + x2) / 2 / I["width"],
                (y + y2) / 2 / I["height"],
                (x2 - x) / I["width"],
                (y2 - y) / I["height"],
            ),
        )
    )
    pos[f].append(((x + x2) / 2 / I["width"], (y + y2) / 2 / I["height"]))
m = {f: np.median(v, 0) for f, v in pos.items()}
up = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
lo = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
for n, o in (("upper", up), ("lower", lo)):
    xs = [m[f][0] for f in o]
    print(n, "jaw, left to right in order:", all(np.diff(xs) > 0), np.round(xs, 2).tolist())
print("upper teeth above lower teeth:", max(m[f][1] for f in up) < min(m[f][1] for f in lo))
print("invalid boxes:", bad)
dup = sum(sum(c > 1 for c in collections.Counter(k for k, _ in v).values()) for v in by.values())
print("tooth numbers used twice in one radiograph:", dup)
(O / "images" / "test").mkdir(parents=True, exist_ok=True)
(O / "labels" / "test").mkdir(parents=True, exist_ok=True)
sz = 0
for i, I in im.items():
    p = D / "xrays" / I["file_name"]
    s = Path(I["file_name"]).stem
    with Image.open(p) as z:
        sz += z.size != (I["width"], I["height"])
    l = O / "images" / "test" / I["file_name"]
    if not l.exists():
        l.symlink_to(p)
    (O / "labels" / "test" / f"{s}.txt").write_text(
        "".join(f"{c} " + " ".join(f"{u:.10f}" for u in v) + "\n" for c, v in by[i])
    )
print("size mismatches:", sz, "images:", len(im), "boxes:", sum(map(len, by.values())))
names = {
    c["id"] - 1: c["name"] for c in json.load(open(AKUDENTAL / "akudental_instances.json"))["categories"]
}
print("class order matches AKUDENTAL:", [names[k][:2] for k in range(32)] == [str(f) for f in fdi])
(O / "data.yaml").write_text(
    yaml.safe_dump(
        dict(path=str(O), train="images/test", val="images/test", test="images/test", nc=35, names=names),
        allow_unicode=True,
        sort_keys=False,
    )
)
