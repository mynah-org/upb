#!/usr/bin/env python3
"""TAE step 2b (CPU): candidate delta = B11 lora4000 delta + (refitted head - Mixed23 head), written as
RUN/train/delta_004000.safetensors with B11's .json metadata (+ head provenance) so that jobs/ta2_eval.sh evaluates it
unchanged through the serving decoder. The original B11 files are only read. A refitted head is NEVER a training parent.
usage: make_delta.py FIT_DIR RUN_DIR"""
import json, sys
from pathlib import Path
import torch, safetensors.torch
B11 = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/B11-ta3-lora4000-20261204T031320Z/train/delta_004000"
fit, run = Path(sys.argv[1]), Path(sys.argv[2]); out = run / "train"; out.mkdir(parents=True, exist_ok=True)
d = safetensors.torch.load_file(str(B11.with_suffix(".safetensors")))
assert not any("out_eos" in k for k in d)
h0, h1 = torch.load(fit / "head_orig.pt"), torch.load(fit / "head_refit.pt", weights_only=False)
w0, w1 = h0["weight"].float().reshape(1, -1), torch.as_tensor(h1["weight"]).float().reshape(1, -1)
b0, b1 = h0["bias"].float().reshape(1), torch.as_tensor(h1["bias"]).float().reshape(1)
d["out_eos.weight"] = (w1 - w0).contiguous(); d["out_eos.bias"] = (b1 - b0).contiguous()
safetensors.torch.save_file(d, str(out / "delta_004000.safetensors"))
meta = json.loads(B11.with_suffix(".json").read_text())
meta.update(eos_head="refit on the adapted backbone's own trajectories (regression/ta_eos/refit)", eos_head_fit_dir=str(fit),
            parent_delta=str(B11.with_suffix(".safetensors")), never_a_training_parent=True,
            head_cos=float(torch.nn.functional.cosine_similarity(w0, w1)[0]), head_bias=[float(b0), float(b1)])
(out / "delta_004000.json").write_text(json.dumps(meta, indent=1) + "\n")
print(json.dumps({k: meta[k] for k in ("head_cos", "head_bias", "step")}))
