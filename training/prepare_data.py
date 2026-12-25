"""Build the detection data of the five official AKUDENTAL folds in training/data/.

Clone https://github.com/melihoz/AKUDENTAL to training/repo first (commit in SOURCE_COMMIT.txt).
Boxes come from akudental_instances.json; the fold membership comes from the official fold folders.
Images are linked, not copied.
"""

import json, hashlib, collections, shutil, sys
from pathlib import Path
import yaml
from PIL import Image

W = Path(__file__).resolve().parent
A = W / "repo" / "AKUDENTAL"
OUT = W / "data"
SHA = (W / "SOURCE_COMMIT.txt").read_text().strip()
report = {"source_commit": SHA, "checks": {}}

coco = json.loads((A / "akudental_instances.json").read_text())
names = {c["id"] - 1: c["name"] for c in coco["categories"]}
assert sorted(names) == list(range(35))
stem2im = {Path(i["file_name"]).stem: i for i in coco["images"]}
byimg = collections.defaultdict(list)
for a in coco["annotations"]:
    byimg[a["image_id"]].append(a)

# image integrity and duplicates
pix, files = {}, {}
for st, im in stem2im.items():
    p = A / "images" / im["file_name"]
    files[st] = hashlib.sha256(p.read_bytes()).hexdigest()
    with Image.open(p) as I:
        I.verify()
    with Image.open(p) as I:
        assert I.size == (im["width"], im["height"]), st
        h = hashlib.sha256(I.convert("L").tobytes()).hexdigest()
    pix.setdefault(h, []).append(st)
dups = [v for v in pix.values() if len(v) > 1]
report["checks"]["images"] = len(stem2im)
report["checks"]["pixel_duplicate_groups"] = dups
assert not dups

# detection labels from the COCO boxes, compared with yolo_labels of the source repository
det_lines, maxdiff = {}, 0.0
yl_conf = collections.Counter()
for st, im in stem2im.items():
    w, h = im["width"], im["height"]
    rows = []
    for a in byimg[im["id"]]:
        x, y, bw, bh = a["bbox"]
        v = [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
        assert all(0 <= t <= 1 for t in v)
        rows.append((a["category_id"] - 1, v))
    det_lines[st] = rows
    ref = [
        (int(float(l.split()[0])), [float(t) for t in l.split()[1:5]])
        for l in (A / "yolo_labels" / (st + ".txt")).read_text().splitlines()
        if l.strip()
    ]
    assert len(ref) == len(rows), st
    for c, b in ref:
        d = [max(abs(p - q) for p, q in zip(b, v)) for _, v in rows]
        k = d.index(min(d))
        maxdiff = max(maxdiff, d[k])
        yl_conf[(c, rows[k][0])] += 1
report["checks"]["det_box_vs_repo_yolo_labels_maxabs"] = maxdiff
assert maxdiff < 1e-4, maxdiff
dis = {f"{names[a]} -> {names[b]}": v for (a, b), v in yl_conf.items() if a != b}
report["checks"]["repo_yolo_labels_class_disagreements_vs_coco"] = sum(dis.values())
report["repo_yolo_labels_disagreement_pairs"] = dis
# In the COCO file and in the official fold labels, quadrants 1 and 4 are on the left of the image.
# In the folder yolo_labels, quadrants 3 and 4 are exchanged; that folder is not used.

# folds
manifest = {}
for f in range(5):
    src = A / "folds" / f"AKUDENTAL_YOLO_SEG_FOLD_{f}" / "labels"
    splits = {s: sorted(p.stem for p in (src / s).glob("*.txt")) for s in ("train", "val", "test")}
    allst = set().union(*map(set, splits.values()))
    assert allst == set(stem2im), f
    assert sum(len(v) for v in splits.values()) == len(stem2im)
    manifest[f] = splits
    for task in ("detect",):
        root = OUT / f"fold{f}" / task
        if root.exists():
            shutil.rmtree(root)
        for s, stems in splits.items():
            (root / "images" / s).mkdir(parents=True)
            (root / "labels" / s).mkdir(parents=True)
            for st in stems:
                im = stem2im[st]
                (root / "images" / s / im["file_name"]).symlink_to(A / "images" / im["file_name"])
                (root / "labels" / s / (st + ".txt")).write_text(
                    "".join(f"{c} " + " ".join(f"{t:.10f}" for t in v) + "\n" for c, v in det_lines[st])
                )
        (root / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(root),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "nc": 35,
                    "names": names,
                },
                allow_unicode=True,
                sort_keys=False,
            )
        )

held = collections.Counter(st for f in manifest for s in ("val", "test") for st in manifest[f][s])
report["checks"]["each_image_held_out_exactly_once"] = set(held.values()) == {1} and len(held) == len(stem2im)
report["checks"]["images_ever_in_test"] = len({st for f in manifest for st in manifest[f]["test"]})
report["split_sizes"] = {f: {s: len(v) for s, v in manifest[f].items()} for f in manifest}
cls_count = collections.Counter(a["category_id"] - 1 for a in coco["annotations"])
report["class_counts_total"] = {names[i]: cls_count[i] for i in range(35)}
report["class_counts_per_fold_split"] = {
    f: {
        s: dict(
            sorted(
                collections.Counter(
                    a["category_id"] - 1 for st in manifest[f][s] for a in byimg[stem2im[st]["id"]]
                ).items()
            )
        )
        for s in manifest[f]
    }
    for f in manifest
}
(W / "split_manifest.json").write_text(
    json.dumps({"source_commit": SHA, "folds": manifest, "image_file_sha256": files}, indent=1)
)
(W / "data_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(json.dumps(report["checks"], ensure_ascii=False))
print(report["split_sizes"])
