"""Track B7 preparation (access-first): a research copy of Mixed23 in which ONLY the text table differs, taken from the
Tamil table-only arm (4000 steps). Every backbone weight is byte-identical to the released model (checked). CPU."""
import json, hashlib, shutil
from pathlib import Path
import safetensors.torch as st, torch
S = Path.home() / "fable-upb-staging"; SRC = Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3"; DST = S / "checkpoints/ta2_merged/hf_v3_ta_table4000"; DST.mkdir(parents=True, exist_ok=True)
m = st.load_file(str(SRC / "model.safetensors")); ref = {k: v.clone() for k, v in m.items()}; d = st.load_file(str(S / "checkpoints/ta2_deltas/table_only/delta_004000.safetensors"))
for k, v in d.items():
    kk = "flow_lm." + k; assert kk in m and m[kk].shape == v.shape, kk; m[kk] = (m[kk].float() + v.float()).to(m[kk].dtype)
changed = [k for k in m if not torch.equal(m[k], ref[k])]; assert changed == ["flow_lm.conditioner.embed.weight"], changed
rows = int(((m[changed[0]] - ref[changed[0]]).abs().sum(1) > 0).sum())
st.save_file(m, str(DST / "model.safetensors"))
for f in SRC.iterdir():
    if f.name != "model.safetensors" and not (DST / f.name).exists(): (shutil.copytree if f.is_dir() else shutil.copy2)(f, DST / f.name)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"base_sha256": sha(SRC / "model.safetensors"), "delta": "B3-ta2-table_only step 4000", "merged_sha256": sha(DST / "model.safetensors"), "tensors_changed": changed, "table_rows_changed": rows, "note": "research artifact, not a release; backbone weights identical to Mixed23"}, open(DST / "MERGED_FROM.json", "w"), indent=1)
print("changed", changed, "table rows changed", rows)
