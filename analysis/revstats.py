"""Bootstrap of the COCO average precision, operating point, confusion matrix and charting outcomes."""

from fusion import *
from cocolib import make_gt
import io, contextlib
from pycocotools.cocoeval import COCOeval

BG = 35


def prep(P, g, ncat=35, maxdet=300):
    """Matches of COCOeval: image -> class -> (scores, true positives at 10 IoU thresholds), and object counts."""
    C = make_gt(g, ncat)
    A = []
    for im in C.dataset["images"]:
        p = P[im["file_name"]]
        for b, s, c in zip(p["xyxy"], p["conf"], p["cls"]):
            if c < ncat:
                A.append([im["id"], b[0], b[1], b[2] - b[0], b[3] - b[1], s, int(c) + 1])
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(C, C.loadRes(np.array(A, float)), "bbox")
        e.params.maxDets = [maxdet]
        e.params.areaRng = [[0, 1e10]]
        e.params.areaRngLbl = ["all"]
        e.evaluate()
    n = len(C.dataset["images"])
    S = [[None] * ncat for _ in range(n)]
    G = np.zeros((n, ncat), int)
    for k in range(ncat):
        for i in range(n):
            v = e.evalImgs[k * n + i]
            if v is None:
                continue
            S[i][k] = (np.array(v["dtScores"]), v["dtMatches"] > 0)
            G[i, k] = len(v["gtIds"])
    return S, G


RT = np.linspace(0, 1, 101)


def ap(pr, idx=None):
    S, G = pr
    idx = range(len(S)) if idx is None else idx
    K = G.shape[1]
    out = np.full((K, 10), np.nan)
    for k in range(K):
        n = G[list(idx), k].sum()
        if n == 0:
            continue
        L = [S[i][k] for i in idx if S[i][k] is not None and len(S[i][k][0])]
        if not L:
            out[k] = 0
            continue
        s = np.concatenate([a for a, _ in L])
        t = np.concatenate([b for _, b in L], 1)[:, np.argsort(-s, kind="mergesort")]
        tp = t.cumsum(1)
        rc = tp / n
        p = tp / np.arange(1, t.shape[1] + 1)
        p = np.maximum.accumulate(p[:, ::-1], 1)[:, ::-1]
        for j in range(10):
            q = np.searchsorted(rc[j], RT, side="left")
            ok = q < t.shape[1]
            out[k, j] = p[j][q[ok]].sum() / 101
    return out


def mAP(pr, idx=None):
    return float(np.nanmean(ap(pr, idx)))


def _bs(a):
    """a = (A for 5 folds, B for 5 folds, seed, n) -> differences A - B averaged over the folds"""
    A, B, seed, n = a
    r = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        x = []
        for u, v in zip(A, B):
            i = r.integers(0, len(u[0]), len(u[0]))
            x.append(mAP(u, i) - mAP(v, i))
        d.append(np.mean(x))
    return d


def boot(A, B, n=1000, procs=5):
    import multiprocessing as mp

    with mp.get_context("fork").Pool(procs) as P:
        d = np.concatenate(P.map(_bs, [(A, B, 100 + i, n // procs) for i in range(procs)]))
    return dict(
        diff=float(np.mean([mAP(u) - mAP(v) for u, v in zip(A, B)])),
        lo=float(np.percentile(d, 2.5)),
        hi=float(np.percentile(d, 97.5)),
        p1=float((np.sum(d <= 0) + 1) / (len(d) + 1)),
        n=len(d),
    )


def assign(g, p, thr):
    """Two-stage matching of the article: same class first, then any class (IoU >= 0.5).

    Returns the predicted class of each object (BG if missed), the unmatched predictions,
    the predictions above the threshold and the IoU matrix.
    """
    m = p["conf"] >= thr
    xy, cl, cf = p["xyxy"][m], p["cls"][m], p["conf"][m]
    I = box_iou(g["xyxy"], xy)
    G = np.full(len(g["cls"]), -1)
    U = np.full(len(cl), -1)
    for i in np.argsort(-cf, kind="stable"):
        c = np.where((G < 0) & (g["cls"] == cl[i]) & (I[:, i] >= 0.5))[0]
        if len(c):
            j = c[np.argmax(I[c, i])]
            G[j] = i
            U[i] = j
    for v, j, i in sorted(
        [(I[j, i], j, i) for j in np.where(G < 0)[0] for i in np.where(U < 0)[0] if I[j, i] >= 0.5],
        reverse=True,
    ):
        if G[j] < 0 and U[i] < 0:
            G[j] = i
            U[i] = j
    return (
        np.array([cl[i] if i >= 0 else BG for i in G]),
        np.where(U < 0)[0],
        dict(xyxy=xy, cls=cl, conf=cf, U=U),
        I,
    )


def f1_thr(Ps, gs, grid=np.arange(0.05, 0.951, 0.025)):
    """Confidence threshold with the highest F1 on the pooled validation folds."""
    b = (-1, 0)
    for t in grid:
        tp = n = m = 0
        for P, g in zip(Ps, gs):
            for s in g:
                a, _, q, _ = assign(g[s], P[s], t)
                tp += (a == g[s]["cls"]).sum()
                n += len(q["cls"])
                m += len(a)
        f = 2 * tp / (n + m)
        if f > b[0]:
            b = (f, round(float(t), 3))
    return b


def charts(Ps, gs, thr):
    """Counts per radiograph, confusion matrix and predicted class of each object."""
    rows = []
    cm = np.zeros((36, 36), int)
    teeth = []
    for f, (P, g) in enumerate(zip(Ps, gs)):
        for s in g:
            G = g[s]
            a, u, q, I = assign(G, P[s], thr)
            T = G["cls"] < 32
            for c, x in zip(G["cls"], a):
                cm[c, x] += 1
            for i in u:
                cm[BG, q["cls"][i]] += 1
            pt = q["cls"] < 32
            pres = set(G["cls"][T])
            miss = set(range(32)) - pres
            IT = (
                box_iou(q["xyxy"], G["xyxy"][T]).max(1)
                if T.any() and len(q["cls"])
                else np.zeros(len(q["cls"]))
            )
            fm = set(q["cls"][pt]) & miss
            empty = set(q["cls"][pt & (IT < 0.5)]) & miss
            okT = bool((a[T] == G["cls"][T]).all()) and set(q["cls"][pt]) == pres and pt.sum() == T.sum()
            okA = okT and bool((a == G["cls"]).all()) and len(q["cls"]) == len(a)
            rows.append(
                dict(
                    fold=f,
                    stem=s,
                    teeth=int(T.sum()),
                    correct=int((a[T] == G["cls"][T]).sum()),
                    detected=int(((a[T] < 32)).sum()),
                    misnum=int(((a[T] < 32) & (a[T] != G["cls"][T])).sum()),
                    missed=int((a[T] == BG).sum()),
                    missing_pos=len(miss),
                    false_missing=len(fm),
                    false_empty=len(empty),
                    chart_ok=okT,
                    full_ok=okA,
                    tp=int((a == G["cls"]).sum()),
                    fp=int(len(q["cls"]) - (a == G["cls"]).sum()),
                    fn=int((a != G["cls"]).sum()),
                )
            )
            for c, x in zip(G["cls"], a):
                teeth.append((f, s, int(c), int(x)))
    return rows, cm, teeth


def errtypes(cm):
    t = dict(adjacent=0, other_quadrant=0, other_tooth=0, tooth_rest=0, rest_rest=0)
    for a in range(35):
        for b in range(35):
            n = int(cm[a, b])
            if a == b or not n:
                continue
            if a < 32 and b < 32:
                t[
                    (
                        "adjacent"
                        if a // 8 == b // 8 and abs(a - b) == 1
                        else "other_quadrant" if a % 8 == b % 8 else "other_tooth"
                    )
                ] += n
            else:
                t["tooth_rest" if (a < 32) != (b < 32) else "rest_rest"] += n
    t.update(confusions=sum(t.values()), missed=int(cm[:35, BG].sum()), fp_bg=int(cm[BG, :35].sum()))
    return t
