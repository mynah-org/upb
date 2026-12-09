import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
td, init, dc, out, m = sys.argv[1:]
Path(out).mkdir(parents=True, exist_ok=True)
t = st.load_file(td); meta = json.loads(Path(td).with_suffix(".json").read_text())
name = Path(out).name; rep = {"train_delta": td, "init": init}
if init == "c75_75":
    c = st.load_file(dc); assert set(c) == set(t), "key sets differ"
    e = {k: (c[k] + t[k]).contiguous() for k in t}
    W = st.load_file(f"{m}/model.safetensors")
    mk = lambda k: next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in W)
    rep["parity_max_abs"] = max(float(((W[mk(k)] + e[k]) - ((W[mk(k)] + c[k]) + t[k])).abs().max()) for k in t)
    rep["parity"] = "PASS" if rep["parity_max_abs"] <= 1e-5 else "FAIL"
else:
    e = t; rep["parity"] = "IDENTITY (trainer delta is already relative to Mixed23)"
p = Path(out) / f"delta_{name}.safetensors"; st.save_file(e, str(p))
meta.update({"arm": name, "base_model_sha256": "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e", "init": init,
             "export": "effective final weights - immutable Mixed23 (fp32)", "never_production": True, "research_lineage": "weekend DGX2 B30",
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
p.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
rep["sha256"] = meta["sha256"]; print("EXPORT", name, json.dumps(rep))
