"""Train and evaluate the jobs in jobs.json: python worker.py <gpu>

Several workers can run at the same time; each job is taken once.
"""

import os, sys, json, time, traceback, shutil, socket, csv
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
W = Path(__file__).resolve().parent
PRE = W / "weights_pretrained"
os.chdir(PRE)
import torch, ultralytics
from ultralytics import YOLO, RTDETR

gpu = int(sys.argv[1])
only = sys.argv[2] if len(sys.argv) > 2 else None
jobs = json.loads((W / "jobs.json").read_text())
O = W
STATUS, CLAIM = O / "status", O / "claims"
STATUS.mkdir(parents=True, exist_ok=True)
CLAIM.mkdir(parents=True, exist_ok=True)
VERS = dict(
    ultralytics=ultralytics.__version__,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu_name=torch.cuda.get_device_name(gpu),
    python=sys.version.split()[0],
)


def tolist(x):
    try:
        return x.tolist()
    except Exception:
        return x


def block(m):
    d = {}
    for k in ("map", "map50", "map75", "mp", "mr"):
        try:
            d[k] = float(getattr(m, k))
        except Exception:
            pass
    for k in ("ap_class_index", "ap50", "ap", "p", "r", "f1", "maps"):
        try:
            d[k] = tolist(getattr(m, k))
        except Exception:
            pass
    return d


def evaluate(Model, best, j, split):
    data = W / "data" / f"fold{j['fold']}" / j["task"] / "data.yaml"
    out = O / "eval" / j["protocol"] / j["task"] / f"fold{j['fold']}"
    r = Model(str(best)).val(
        data=str(data),
        split=split,
        imgsz=j["train_args"]["imgsz"],
        batch=4,
        device=gpu,
        project=str(out),
        name=f"{j['tag']}_{split}",
        exist_ok=True,
        save_json=True,
        plots=True,
        verbose=False,
    )
    res = dict(
        split=split,
        results_dict={k: float(v) for k, v in r.results_dict.items()},
        speed_ms=r.speed,
        box=block(r.box),
        save_dir=str(r.save_dir),
    )
    try:
        res["confusion_matrix"] = r.confusion_matrix.matrix.tolist()
    except Exception:
        pass
    return res


for j in jobs:
    if only and j["protocol"] != only:
        continue
    st = STATUS / (j["id"] + ".json")
    if st.exists() and json.loads(st.read_text()).get("state") == "done":
        continue
    try:
        (CLAIM / j["id"]).mkdir()
    except FileExistsError:
        continue
    t0 = time.time()

    def save(state, **kw):
        st.write_text(
            json.dumps(
                dict(
                    job=j,
                    state=state,
                    gpu=gpu,
                    host=socket.gethostname(),
                    versions=VERS,
                    started=t0,
                    time=time.time(),
                    **kw,
                ),
                indent=1,
                default=str,
            )
        )

    try:
        save("running")
        print(time.strftime("%F %T"), "START", j["id"], flush=True)
        Model = RTDETR if j["model"].startswith("rtdetr") else YOLO
        run_root = O / "runs" / j["protocol"] / j["task"] / f"fold{j['fold']}"
        if (run_root / j["tag"]).exists():
            shutil.rmtree(run_root / j["tag"])
        model = Model(str(PRE / j["model"]))
        model.train(
            data=str(W / "data" / f"fold{j['fold']}" / j["task"] / "data.yaml"),
            project=str(run_root),
            name=j["tag"],
            exist_ok=False,
            device=gpu,
            workers=4,
            plots=True,
            **j["train_args"],
        )
        best = Path(model.trainer.best)
        train_s = time.time() - t0
        rows = list(csv.DictReader(open(best.parent.parent / "results.csv")))
        try:
            from ultralytics.utils.torch_utils import get_flops

            nn_ = Model(str(best)).model
            info = dict(
                params=int(sum(x.numel() for x in nn_.parameters())),
                gflops_640=float(get_flops(nn_, 640)),
                gflops_trainsize=float(get_flops(nn_, j["train_args"]["imgsz"])),
            )
        except Exception as e:
            info = dict(err=repr(e))
        results = {s: evaluate(Model, best, j, s) for s in ("val", "test")}
        save(
            "done",
            train_seconds=train_s,
            total_seconds=time.time() - t0,
            epochs_run=len(rows),
            best=str(best),
            run_dir=str(best.parent.parent),
            model_info=info,
            results=results,
        )
        print(
            time.strftime("%F %T"),
            "DONE",
            j["id"],
            round(results["test"]["box"].get("map", -1), 4),
            flush=True,
        )
    except Exception:
        save("failed", error=traceback.format_exc())
        print(time.strftime("%F %T"), "FAILED", j["id"], flush=True)
        shutil.rmtree(CLAIM / j["id"], ignore_errors=True)
    finally:
        try:
            del model
        except Exception:
            pass
        torch.cuda.empty_cache()
print(time.strftime("%F %T"), "QUEUE FINISHED", flush=True)
