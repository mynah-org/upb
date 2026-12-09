import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
m, dp, md = sys.argv[1:]
W = st.load_file(f"{m}/model.safetensors"); d = st.load_file(dp)
for k, t in d.items():
    mk = next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in W)
    W[mk] = (W[mk] + t).contiguous()
st.save_file(W, f"{md}/model.safetensors")
sha = hashlib.sha256(Path(f"{md}/model.safetensors").read_bytes()).hexdigest()
json.dump({"base": "Mixed23 hf_v3 08d0698a", "added": dp, "added_sha256": hashlib.sha256(Path(dp).read_bytes()).hexdigest(), "model_sha256": sha,
           "disposable": True, "never_production": True}, open(f"{md}/INIT.json", "w"), indent=1)
print("INIT_BUILT", sha)
