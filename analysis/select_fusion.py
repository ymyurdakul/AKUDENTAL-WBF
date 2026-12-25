"""Evaluate the fusion rules on the validation folds, then test the best setting of each rule.

Writes work/fusion_val_grid.json and work/fusion_test.json (stored copies are in results/).
"""

import json
import multiprocessing as mp
import sys

import numpy as np
from cocolib import coco_eval, make_gt
from fusion import RANK, gt, predict
from paths import WORK

IOU = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
SIGMA = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
RULES = [
    "nms",
    "softnms_linear",
    "softnms_gauss",
    "wbf_unique",
    "avgbox_maxscore",
    "topbox_support",
    "topbox_maxscore",
]
GRID = [("wbf", K, t) for K in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 41) for t in IOU[4:11]]
GRID += [(m, K, p) for K in (3, 5, 10) for m in RULES for p in (SIGMA if m == "softnms_gauss" else IOU)]


def job(a):
    method, K, par, fold, split = a
    return a, coco_eval(predict(method, par, RANK[:K], fold, split), make_gt(gt(fold, split)))


def run(items, workers):
    with mp.get_context("fork").Pool(workers) as pool:
        return dict(pool.imap_unordered(job, items, chunksize=2))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    r = run([(*g, f, "val") for g in GRID for f in range(5)], workers)
    val = [
        dict(method=m, K=K, par=p, val=[r[(m, K, p, f, "val")]["map"] for f in range(5)]) for m, K, p in GRID
    ]
    best = {}
    for v in val:
        k = (v["method"], v["K"])
        if k not in best or np.mean(v["val"]) > np.mean(best[k]["val"]):
            best[k] = v
    chosen = [(m, K, v["par"]) for (m, K), v in best.items()] + [("wbf", 5, 0.75), ("wbf", 3, 0.75)]
    r = run([(*g, f, "test") for g in chosen for f in range(5)], workers)
    test = []
    for m, K, p in chosen:
        q = [r[(m, K, p, f, "test")] for f in range(5)]
        v = [x["map"] for x in q]
        test.append(dict(method=m, K=K, par=p, map=np.mean(v), sd=np.std(v, ddof=1), folds=v))
        test[-1].update(map50=np.mean([x["map50"] for x in q]), map75=np.mean([x["map75"] for x in q]))
        print(f"{m:16s} K={K:2d} parameter={p:<5} test mAP50-95 {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    WORK.mkdir(exist_ok=True)
    json.dump(val, open(WORK / "fusion_val_grid.json", "w"), indent=1)
    json.dump(test, open(WORK / "fusion_test.json", "w"), indent=1)
