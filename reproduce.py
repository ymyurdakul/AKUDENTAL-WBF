"""Recompute the main results of the article from the stored predictions (no GPU needed).

git clone https://github.com/melihoz/AKUDENTAL training/repo
python reproduce.py                    Tables 5 and 7
python reproduce.py --detectors        test results of the 41 detectors (Table 4)
python reproduce.py --bootstrap 1000   95% confidence interval of the improvement over YOLO26x
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from cocolib import coco_eval, make_gt
from fusion import RANK, TOP5, gt, predict
from paths import AKUDENTAL, RESULTS
from revstats import assign, boot, f1_thr, prep

SEEDS = ["yolo26x"] + [f"yolo26x_s{s}_i960" for s in (1, 2, 3, 4)]
TTA = ["yolo26x"] + [f"yolo26x_tta{s}" for s in (832, 896, 1024, 1088)]
# name in table5.json: (label, fusion rule, parameter, detectors)
CONFIGS = {
    "YOLO26x": ("YOLO26x", "single", None, ["yolo26x"]),
    "YOLO26x 1280": ("YOLO26x, 1280 px", "single", None, ["yolo26x_s42_i1280"]),
    "YOLO26x 1536": ("YOLO26x, 1536 px", "single", None, ["yolo26x_s42_i1536"]),
    "TTA-5": ("YOLO26x, 5-scale TTA", "wbf", 0.85, TTA),
    "NMS-5": ("NMS, top 5", "nms", 0.8, TOP5),
    "SoftNMS-5": ("Soft-NMS, top 5", "softnms_gauss", 0.6, TOP5),
    "5xYOLO26x": ("WBF, 5 x YOLO26x", "wbf", 0.75, SEEDS),
    "WBF-3": ("WBF, top 3", "wbf", 0.75, RANK[:3]),
    "WBF-5": ("WBF, top 5 (proposed)", "wbf", 0.75, TOP5),
    "WBF-30": ("WBF, top 30", "wbf", 0.8, RANK[:30]),
}


def average_precision(job):
    key, method, par, models, fold = job
    r = coco_eval(predict(method, par, models, fold, "test"), make_gt(gt(fold, "test")))
    return key, fold, (r["map"], r["map50"], r["map75"])


def operating_point(key):
    """Threshold selected on the validation folds, then counts on the test folds."""
    _, method, par, models = CONFIGS[key]
    folds = range(5)
    thr = f1_thr([predict(method, par, models, f, "val") for f in folds], [gt(f, "val") for f in folds])[1]
    tp = fp = fn = 0
    for f in folds:
        p, g = predict(method, par, models, f, "test"), gt(f, "test")
        for s in g:
            a, _, q, _ = assign(g[s], p[s], thr)
            n = int((a == g[s]["cls"]).sum())
            tp, fp, fn = tp + n, fp + len(q["cls"]) - n, fn + len(a) - n
    return key, (thr, tp, fp, fn, 2 * tp / (2 * tp + fp + fn))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", action="store_true", help="evaluate the 41 single detectors")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N", help="number of bootstrap resamples")
    ap.add_argument("--workers", type=int, default=min(8, mp.cpu_count()))
    o = ap.parse_args()
    if not (AKUDENTAL / "akudental_instances.json").exists():
        sys.exit("AKUDENTAL not found. Run: git clone https://github.com/melihoz/AKUDENTAL training/repo")

    if o.detectors:
        configs = {m: (m, "single", None, [m]) for m in RANK}
        paper = {r["model"]: r for r in json.load(open(RESULTS / "table4.json"))}
    else:
        configs = CONFIGS
        paper = {r["k"]: r for r in json.load(open(RESULTS / "table5.json"))}
    jobs = [(k, *c[1:], f) for k, c in configs.items() for f in range(5)]
    res = {k: {} for k in configs}
    with mp.get_context("fork").Pool(o.workers) as pool:
        for k, f, v in pool.imap_unordered(average_precision, jobs):
            res[k][f] = v
        points = {} if o.detectors else dict(pool.imap_unordered(operating_point, configs))

    print(f"{'Test folds':24s} {'mAP50-95':>15s} {'mAP50':>7s} {'mAP75':>7s}   {'article':>7s}")
    worst = 0
    for k, c in configs.items():
        v = np.array([res[k][f] for f in range(5)])
        m, sd = v.mean(0), v[:, 0].std(ddof=1)
        worst = max(worst, abs(m[0] - paper[k]["map"]))
        print(f"{c[0]:24s} {m[0]:7.4f} ± {sd:.4f} {m[1]:7.4f} {m[2]:7.4f}   {paper[k]['map']:7.4f}")
    print(f"Largest difference from the article: {worst:.6f}")

    if points:
        print(f"\n{'Operating point':24s} {'threshold':>9s} {'TP':>5s} {'FP':>4s} {'FN':>4s} {'F1':>7s}")
        for k in configs:
            thr, tp, fp, fn, f1 = points[k]
            print(f"{configs[k][0]:24s} {thr:9.3f} {tp:5d} {fp:4d} {fn:4d} {f1:7.4f}")

    if o.bootstrap and not o.detectors:
        folds = range(5)
        a, b = (
            [prep(predict(*CONFIGS[k][1:], f, "test"), gt(f, "test")) for f in folds]
            for k in ("WBF-5", "YOLO26x")
        )
        r = boot(a, b, o.bootstrap)
        print(f"\nProposed ensemble - YOLO26x: {r['diff']:.4f} (95% CI {r['lo']:.4f} to {r['hi']:.4f})")


if __name__ == "__main__":
    main()
