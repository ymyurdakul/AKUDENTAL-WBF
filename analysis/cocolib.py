"""COCO average precision with pycocotools (at most 300 detections per image)."""

import io, contextlib, numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def make_gt(g, ncat=35):
    ims = []
    an = []
    k = 1
    for i, (s, d) in enumerate(g.items(), 1):
        ims.append(dict(id=i, width=int(d["shape"][1]), height=int(d["shape"][0]), file_name=s))
        for b, c in zip(d["xyxy"], d["cls"]):
            w, h = b[2] - b[0], b[3] - b[1]
            an.append(
                dict(
                    id=k,
                    image_id=i,
                    category_id=int(c) + 1,
                    bbox=[float(b[0]), float(b[1]), float(w), float(h)],
                    area=float(w * h),
                    iscrowd=0,
                )
            )
            k += 1
    C = COCO()
    C.dataset = dict(
        images=ims, annotations=an, categories=[dict(id=j + 1, name=str(j)) for j in range(ncat)]
    )
    with contextlib.redirect_stdout(io.StringIO()):
        C.createIndex()
    return C


def coco_eval(P, C, maxdet=300):
    A = []
    for im in C.dataset["images"]:
        p = P[im["file_name"]]
        for b, s, c in zip(p["xyxy"], p["conf"], p["cls"]):
            A.append([im["id"], b[0], b[1], b[2] - b[0], b[3] - b[1], s, int(c) + 1])
    with contextlib.redirect_stdout(io.StringIO()):
        D = C.loadRes(np.array(A, float))
        e = COCOeval(C, D, "bbox")
        e.params.maxDets = [1, 100, maxdet]
        e.evaluate()
        e.accumulate()
    pr = e.eval["precision"][:, :, :, 0, -1]
    pr = np.where(pr < 0, np.nan, pr)  # [T,R,K]
    ap = np.nanmean(pr, 1).T  # [K,T]
    return dict(
        map=float(np.nanmean(ap)),
        map50=float(np.nanmean(ap[:, 0])),
        map75=float(np.nanmean(ap[:, 5])),
        ap_class=np.nanmean(ap, 1).tolist(),
    )
