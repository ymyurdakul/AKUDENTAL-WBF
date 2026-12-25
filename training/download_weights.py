import json, hashlib, os
from pathlib import Path

W = Path(__file__).resolve().parent
PRE = W / "weights_pretrained"
PRE.mkdir(exist_ok=True)
os.chdir(PRE)
from ultralytics import YOLO, RTDETR
from ultralytics.utils.downloads import attempt_download_asset

models = sorted({j["model"] for j in json.loads((W / "jobs.json").read_text())})
out = {}
for m in models:
    try:
        p = Path(attempt_download_asset(m))
        p = p if p.is_absolute() else PRE / p
        (RTDETR if m.startswith("rtdetr") else YOLO)(str(p))
        out[m] = dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        print("OK", m, out[m]["bytes"], flush=True)
    except Exception as e:
        out[m] = dict(error=repr(e))
        print("ERR", m, repr(e), flush=True)
(W / "pretrained_weights_manifest.json").write_text(json.dumps(out, indent=1))
print("ALL", len(models), "errors", [k for k, v in out.items() if "error" in v])
