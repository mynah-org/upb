"""Track B5b preparation: (1) a MERGED copy of the backbone = Mixed23 + the Tamil adapter delta (4000 steps), in a new
directory (the released model directory is only read); (2) the encoder-realignment data: the Tamil rows used for the
adapter + replay rows of the 23 languages; dev = Tamil evaluation rows + the 23-language dev rows. CPU."""
import json, hashlib, shutil, os
from pathlib import Path
import safetensors.torch as st
S = Path.home() / "fable-upb-staging"; SRC = Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3"; DST = S / "checkpoints/ta2_merged/hf_v3_ta_lora4000"; DST.mkdir(parents=True, exist_ok=True)
m = st.load_file(str(SRC / "model.safetensors")); d = st.load_file(str(S / "checkpoints/ta2_deltas/lora/delta_004000.safetensors")); n = 0
for k, v in d.items():
    kk = "flow_lm." + k; assert kk in m and m[kk].shape == v.shape, kk; m[kk] = (m[kk].float() + v.float()).to(m[kk].dtype); n += 1
st.save_file(m, str(DST / "model.safetensors"))
for f in SRC.iterdir():
    if f.name != "model.safetensors" and not (DST / f.name).exists(): (shutil.copytree if f.is_dir() else shutil.copy2)(f, DST / f.name)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"base": str(SRC), "base_sha256": sha(SRC / "model.safetensors"), "delta": "B3-ta2-lora step 4000", "delta_sha256": sha(S / "checkpoints/ta2_deltas/lora/delta_004000.safetensors"), "merged_sha256": sha(DST / "model.safetensors"), "tensors_changed": n, "note": "research artifact, not a release"}, open(DST / "MERGED_FROM.json", "w"), indent=1)
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16); O = S / "data/ta2_realign"; O.mkdir(parents=True, exist_ok=True)
ta = [json.loads(l) for l in open(S / "run/ta2/ta_train_used.jsonl")]; tev = [json.loads(l) for l in open(S / "run/ta2/ta_eval_fixed.jsonl")]
rep = sorted((json.loads(l) for l in open(S / "data/mls23/train.jsonl")), key=lambda r: h(r["filename"]))[:2300]; dev = [json.loads(l) for l in open(S / "data/mls23/dev.jsonl")]
for name, rows in (("train", ta + rep), ("dev", tev[:60] + dev), ("train_replay_only", rep)):
    open(O / f"{name}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
miss = sum(not os.path.exists(r["audio"]) for r in ta + rep + tev[:60] + dev)
print("merged tensors", n, "| train", len(ta), "+", len(rep), "dev", len(tev[:60]), "+", len(dev), "| missing audio", miss)
