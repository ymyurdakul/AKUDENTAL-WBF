"""External test on DENTEX without retraining (32 tooth classes).

    python dentex_prepare.py       labels in work/dentex_yolo/
    python dentex_eval.py [N]      N bootstrap resamples (default 0)

Predictions are read from predictions/dentex/ (release file predictions_dentex.zip) or, after
infer.py, from work/eval_dentex/. Confidence thresholds are those selected on AKUDENTAL.
"""

import multiprocessing as mp
import sys

import numpy as np
from fusion import TOP5, from_json, fuse, load_npz
from paths import PREDICTIONS, WORK
from revstats import ap, charts, errtypes, prep
from PIL import Image

DATA = WORK / "dentex_yolo"
THRESHOLD = {"YOLO26x": 0.45, "Proposed ensemble": 0.40}


def labels():
    g = {}
    for p in sorted((DATA / "images" / "test").iterdir()):
        with Image.open(p) as im:
            w, h = im.size
        rows = [l.split() for l in open(DATA / "labels" / "test" / f"{p.stem}.txt") if l.strip()]
        c, x, y, bw, bh = np.array(rows, float).T
        box = np.c_[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
        g[p.stem] = dict(cls=c.astype(int), xyxy=box, shape=(h, w))
    return g


def predictions(fold, model, images):
    p = PREDICTIONS / "dentex" / f"fold{fold}" / f"{model}.npz"
    q = (
        load_npz(p)
        if p.exists()
        else from_json(WORK / "eval_dentex" / f"fold{fold}" / model / "predictions.json", images)
    )
    return {s: {k: v[q[s]["cls"] < 32] for k, v in q[s].items()} for s in images}


def evaluate(fold):
    g = labels()
    L = [predictions(fold, m, g) for m in TOP5]
    P = {"YOLO26x": L[0], "Proposed ensemble": {s: fuse([q[s] for q in L], 0.75) for s in g}}
    out = {}
    for name, p in P.items():
        rows, cm, _ = charts([p], [g], THRESHOLD[name])
        s = {k: sum(r[k] for r in rows) for k in ("teeth", "correct", "detected", "chart_ok")}
        out[name] = (prep(p, g, 32), s, errtypes(cm)["adjacent"], len(rows))
    return out


def resample(a):
    prepared, seed, n = a
    r = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = r.integers(0, len(prepared[0][0][0]), len(prepared[0][0][0]))
        x = [[ap(u, i) for u in fold] for fold in prepared]
        d.append(
            np.mean(
                [(np.nanmean(e) - np.nanmean(y), np.nanmean(e[:, 0]) - np.nanmean(y[:, 0])) for y, e in x],
                axis=0,
            )
        )
    return np.array(d)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with mp.get_context("fork").Pool(5) as pool:
        R = pool.map(evaluate, range(5))
        print(
            f"{'DENTEX, mean of five folds':28s} {'mAP50-95':>8s} {'mAP50':>7s} {'teeth %':>8s} {'charts %':>8s} {'adjacent':>8s}"
        )
        for name in THRESHOLD:
            a = [ap(r[name][0]) for r in R]
            print(
                f"{name:28s} {np.mean([np.nanmean(x) for x in a]):8.4f} {np.mean([np.nanmean(x[:, 0]) for x in a]):7.4f}"
                f" {np.mean([100 * r[name][1]['correct'] / r[name][1]['teeth'] for r in R]):8.2f}"
                f" {np.mean([100 * r[name][1]['chart_ok'] / r[name][3] for r in R]):8.2f} {np.mean([r[name][2] for r in R]):8.1f}"
            )
        if n:
            data = [[r[name][0] for name in THRESHOLD] for r in R]
            d = np.concatenate(pool.map(resample, [(data, 100 + i, -(-n // 5)) for i in range(5)]))
            lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            print(
                f"Difference in mAP50-95: 95% CI {lo[0]:.4f} to {hi[0]:.4f}; in mAP50: {lo[1]:.4f} to {hi[1]:.4f}"
            )
