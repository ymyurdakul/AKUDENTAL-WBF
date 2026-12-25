"""Access to labels and predictions, and the box fusion rules (NumPy only)."""

import json
import numpy as np
from paths import AKUDENTAL, PREDICTIONS, TRAINING, WORK

RANK = json.load(open(TRAINING / "val_ranking.json"))["detect"]  # 41 detectors, best validation score first
TOP5 = RANK[:5]
FOLDS = json.load(open(TRAINING / "split_manifest.json"))["folds"]
_labels = {}


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(2)
    return i / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - i + 1e-9)


def gt(fold, split):
    """Ground truth of one fold: image -> class indices, boxes (x1, y1, x2, y2) and image size."""
    if not _labels:
        coco = json.load(open(AKUDENTAL / "akudental_instances.json"))
        name = {}
        for im in coco["images"]:
            name[im["id"]] = im["file_name"].rsplit(".", 1)[0]
            _labels[name[im["id"]]] = dict(cls=[], xyxy=[], shape=(im["height"], im["width"]))
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            d = _labels[name[a["image_id"]]]
            d["cls"].append(a["category_id"] - 1)
            d["xyxy"].append([x, y, x + w, y + h])
        for d in _labels.values():
            d["cls"], d["xyxy"] = np.array(d["cls"], int), np.array(d["xyxy"], float).reshape(-1, 4)
    return {s: _labels[s] for s in FOLDS[str(fold)][split]}


def from_json(path, images):
    """Read the predictions.json file written by Ultralytics val(save_json=True)."""
    o = {s: ([], [], []) for s in images}
    for q in json.load(open(path)):
        b = q["bbox"]
        t = o[str(q["image_id"])]
        t[0].append([b[0], b[1], b[0] + b[2], b[1] + b[3]])
        t[1].append(q["score"])
        t[2].append(q["category_id"] - 1)
    return {
        s: dict(xyxy=np.array(a, float).reshape(-1, 4), conf=np.array(c, float), cls=np.array(l, int))
        for s, (a, c, l) in o.items()
    }


def save_npz(path, pred):
    s = list(pred)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        image=np.array(s),
        count=np.array([len(pred[k]["conf"]) for k in s]),
        xyxy=np.concatenate([pred[k]["xyxy"] for k in s]),
        conf=np.concatenate([pred[k]["conf"] for k in s]),
        cls=np.concatenate([pred[k]["cls"] for k in s]).astype(np.int16),
    )


def load_npz(path):
    z = np.load(path)
    e = np.cumsum(z["count"])
    xyxy, conf, cls = z["xyxy"], z["conf"], z["cls"].astype(int)
    return {
        str(s): dict(xyxy=xyxy[b - n : b], conf=conf[b - n : b], cls=cls[b - n : b])
        for s, n, b in zip(z["image"], z["count"], e)
    }


def load(fold, model, split):
    """Predictions of one detector: image -> boxes, confidences and class indices."""
    p = PREDICTIONS / f"fold{fold}" / f"{model}_{split}.npz"
    if not p.exists():
        j = (
            TRAINING
            / "eval"
            / "B_extended"
            / "detect"
            / f"fold{fold}"
            / f"{model}_{split}"
            / "predictions.json"
        )
        if not j.exists():
            j = WORK / "eval" / f"fold{fold}" / f"{model}_{split}" / "predictions.json"
        save_npz(p, from_json(j, FOLDS[str(fold)][split]))
    return load_npz(p)


def pool(L, skip=0.01):
    x = np.concatenate([p["xyxy"] for p in L])
    c = np.concatenate([p["conf"] for p in L])
    l = np.concatenate([p["cls"] for p in L])
    d = np.concatenate([np.full(len(p["conf"]), i) for i, p in enumerate(L)])
    k = c >= skip
    return x[k], c[k], l[k], d[k]


def top(x, c, l, n=300):
    k = np.argsort(-c, kind="stable")[:n]
    return dict(xyxy=x[k].reshape(-1, 4), conf=c[k], cls=l[k])


def nms(L, thr, skip=0.01):
    x, c, l, _ = pool(L, skip)
    keep = []
    for k in np.unique(l):
        i = np.nonzero(l == k)[0]
        i = i[np.argsort(-c[i], kind="stable")]
        M = box_iou(x[i], x[i])
        alive = np.ones(len(i), bool)
        for a in range(len(i)):
            if alive[a]:
                keep.append(i[a])
                s = M[a] > thr
                s[: a + 1] = False
                alive &= ~s
    keep = np.array(keep, int)
    return top(x[keep], c[keep], l[keep])


def softnms(L, par, kind, skip=0.01, floor=0.001):
    x, c, l, _ = pool(L, skip)
    X, C, Q = [], [], []
    for k in np.unique(l):
        i = np.nonzero(l == k)[0]
        b = x[i]
        s = c[i].copy()
        M = box_iou(b, b)
        alive = np.ones(len(i), bool)
        while alive.any():
            a = int(np.argmax(np.where(alive, s, -1)))
            if s[a] < floor:
                break
            X.append(b[a])
            C.append(s[a])
            Q.append(k)
            alive[a] = False
            o = M[a]
            s = s * np.where(
                alive, (np.where(o > par, 1 - o, 1.0) if kind == "linear" else np.exp(-o * o / par)), 1.0
            )
    return top(np.array(X).reshape(-1, 4), np.array(C), np.array(Q, int))


def fuse(L, thr, coord="avg", score="avg_support", skip=0.01):
    """Weighted boxes fusion (Solovyev et al., 2021) and its component variants.

    coord: avg, confidence-weighted mean of the cluster; top, box with the highest confidence.
    score: avg_support, Eq. 3 of the article; avg_unique, number of different detectors instead of
    number of boxes; avg; max.
    """
    M = len(L)
    x, c, l, d = pool(L, skip)
    X, C, Q = [], [], []
    for k in np.unique(l):
        i = np.nonzero(l == k)[0]
        i = i[np.argsort(-c[i], kind="stable")]
        F = np.zeros((0, 4))
        cl = []
        for a in i:
            if len(F):
                o = box_iou(x[a][None], F)[0]
                j = int(o.argmax())
                if o[j] > thr:
                    cl[j].append(a)
                    w = c[cl[j]]
                    F[j] = (x[cl[j]] * w[:, None]).sum(0) / w.sum()
                    continue
            cl.append([a])
            F = np.vstack([F, x[a]])
        for f, m in zip(F, cl):
            s = c[m]
            X.append(f if coord == "avg" else x[m[0]])
            Q.append(k)
            C.append(
                {
                    "avg_support": s.mean() * min(len(m), M) / M,
                    "avg_unique": s.mean() * len(set(d[m])) / M,
                    "avg": s.mean(),
                    "max": s.max(),
                }[score]
            )
    return top(np.array(X).reshape(-1, 4), np.array(C), np.array(Q, int))


METHODS = {
    "nms": lambda L, p: nms(L, p),
    "softnms_linear": lambda L, p: softnms(L, p, "linear"),
    "softnms_gauss": lambda L, p: softnms(L, p, "gauss"),
    "wbf": lambda L, p: fuse(L, p),
    "wbf_unique": lambda L, p: fuse(L, p, score="avg_unique"),
    "avgbox_maxscore": lambda L, p: fuse(L, p, "avg", "max"),
    "topbox_support": lambda L, p: fuse(L, p, "top", "avg_support"),
    "topbox_maxscore": lambda L, p: fuse(L, p, "top", "max"),
    "single": lambda L, p: top(L[0]["xyxy"], L[0]["conf"], L[0]["cls"]),
}


def predict(method, par, models, f, split):
    c = [load(f, m, split) for m in models]
    return {s: METHODS[method]([q[s] for q in c], par) for s in c[0]}
