"""Train the additional runs in jobs.json (seeds and larger input sizes): python worker.py <gpu>"""

import os, sys, json, time, traceback, shutil, csv
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
ROOT = Path(__file__).resolve().parents[2]
W, R = ROOT / "training", ROOT / "work"
(R / "status").mkdir(parents=True, exist_ok=True)
(R / "claims").mkdir(exist_ok=True)
PRE = W / "weights_pretrained"
os.chdir(PRE)
import torch, ultralytics
from ultralytics import YOLO

gpu = int(sys.argv[1])
jobs = json.loads(Path(__file__).with_name("jobs.json").read_text())
VERS = dict(
    ultralytics=ultralytics.__version__,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(gpu),
    python=sys.version.split()[0],
)


def ev(best, j, split):
    r = YOLO(str(best)).val(
        data=str(W / "data" / f"fold{j['fold']}" / "detect" / "data.yaml"),
        split=split,
        imgsz=j["train_args"]["imgsz"],
        batch=4,
        device=gpu,
        project=str(R / "eval" / f"fold{j['fold']}"),
        name=f"{j['tag']}_{split}",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    return dict(
        map=float(r.box.map),
        map50=float(r.box.map50),
        map75=float(r.box.map75),
        mp=float(r.box.mp),
        mr=float(r.box.mr),
        speed_ms=r.speed,
        ap=r.box.ap.tolist(),
        ap_class_index=r.box.ap_class_index.tolist(),
    )


for j in jobs:
    st = R / "status" / (j["id"] + ".json")
    if st.exists() and json.loads(st.read_text()).get("state") == "done":
        continue
    try:
        (R / "claims" / j["id"]).mkdir()
    except FileExistsError:
        continue
    t0 = time.time()

    def save(state, **k):
        st.write_text(
            json.dumps(
                dict(job=j, state=state, gpu=gpu, versions=VERS, started=t0, time=time.time(), **k),
                indent=1,
                default=str,
            )
        )

    try:
        save("running")
        print(time.strftime("%F %T"), "START", j["id"], flush=True)
        root = R / "runs" / f"fold{j['fold']}"
        if (root / j["tag"]).exists():
            shutil.rmtree(root / j["tag"])
        torch.cuda.reset_peak_memory_stats(gpu)
        m = YOLO(str(PRE / (j["model"] + ".pt")))
        m.train(
            data=str(W / "data" / f"fold{j['fold']}" / "detect" / "data.yaml"),
            project=str(root),
            name=j["tag"],
            exist_ok=False,
            device=gpu,
            workers=3,
            plots=False,
            verbose=False,
            **j["train_args"],
        )
        bs = int(m.trainer.batch_size)
        best = Path(m.trainer.best)
        ts = time.time() - t0
        rows = list(csv.DictReader(open(best.parent.parent / "results.csv")))
        res = {s: ev(best, j, s) for s in ("val", "test")}
        last = best.parent / "last.pt"
        if last.exists():
            last.unlink()
        save(
            "done",
            train_seconds=ts,
            total_seconds=time.time() - t0,
            epochs_run=len(rows),
            batch_actual=bs,
            peak_gb=torch.cuda.max_memory_reserved(gpu) / 2**30,
            best=str(best),
            results=res,
        )
        print(
            time.strftime("%F %T"),
            "DONE",
            j["id"],
            "val %.4f test %.4f" % (res["val"]["map"], res["test"]["map"]),
            f"{ts/60:.1f} dk",
            flush=True,
        )
    except Exception:
        save("failed", error=traceback.format_exc())
        print(time.strftime("%F %T"), "FAILED", j["id"], traceback.format_exc()[-600:], flush=True)
    finally:
        m = None
        torch.cuda.empty_cache()
print(time.strftime("%F %T"), "QUEUE FINISHED", flush=True)
