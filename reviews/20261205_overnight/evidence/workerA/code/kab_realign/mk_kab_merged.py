"""Kabyle realignment preparation (1/2): MERGED research backbone = Mixed23 + the Kabyle adapter delta (K1-kab1b-lora step
4000, adapter + table rows), built like the Tamil one (mk_realign.py), in a NEW directory; Mixed23 is only read. Then a CPU
forward-equivalence check: serving generation (fixed seed, few frames) on a few Kabyle eval rows with (a) the merged model
loaded from disk and (b) Mixed23 + the delta applied in memory (upb_iface.acq.apply_delta, as every evaluation does).
Hashes and the check go to MERGED_FROM.json. usage: mk_kab_merged.py [DELTA DST STEP]  (no args = the K1 merge, unchanged;
args added for the VI-B CC encoder-path replication, PREREG_VI_B_CC_REP_20261204.md; DST must not exist)"""
import json, hashlib, shutil, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
SRC = E / "upb-remote/hf_v3"; DST = S / "checkpoints/kab1b_merged/hf_v3_kab_lora4000"; DELTA = S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"
STEP = 4000
if len(sys.argv) > 1:
    DELTA, DST, STEP = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    assert not DST.exists(), f"{DST} exists: refusing"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "fable-experiments")]
import numpy as np, torch, safetensors.torch as st
torch.set_num_threads(6)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
base_sha = sha(SRC / "model.safetensors"); assert base_sha == "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e", base_sha
dmeta = json.load(open(DELTA.with_suffix(".json"))); assert dmeta["base_model_sha256"] == base_sha and dmeta["step"] == STEP and dmeta["arm"] == "lora"
if not (DST / "model.safetensors").exists():
    DST.mkdir(parents=True, exist_ok=True)
    m = st.load_file(str(SRC / "model.safetensors")); d = st.load_file(str(DELTA)); n = 0; table_rows = 0
    for k, v in d.items():
        kk = "flow_lm." + k; assert kk in m and m[kk].shape == v.shape, kk
        if k == "conditioner.embed.weight": table_rows = int((v.abs().sum(1) > 0).sum())
        m[kk] = (m[kk].float() + v.float()).to(m[kk].dtype); n += 1
    st.save_file(m, str(DST / "model.safetensors")); del m
    for f in SRC.iterdir():
        if f.name != "model.safetensors" and not (DST / f.name).exists(): (shutil.copytree if f.is_dir() else shutil.copy2)(f, DST / f.name)
    json.dump({"base": str(SRC), "base_sha256": base_sha, "delta": ("K1-kab1b-lora step 4000 (worker B run " + (S / "checkpoints/kab1b_deltas/lora/SOURCE_RUN.txt").read_text().strip() + ")") if len(sys.argv) == 1 else f"{DELTA} (step {STEP})",
               "delta_sha256": sha(DELTA), "delta_plan_sha256": dmeta["plan_sha256"], "merged_sha256": sha(DST / "model.safetensors"), "tensors_changed": n,
               "table_rows_changed": table_rows, "note": "research artifact, not a release"}, open(DST / "MERGED_FROM.json", "w"), indent=1)
meta = json.load(open(DST / "MERGED_FROM.json"))
print("merged", meta)
# forward equivalence (CPU)
from hybrid.tts.phonemes import batch as serving
from upb_iface import acq
rows = [json.loads(l) for l in open(S / "run/kab1b/eval.jsonl")]
kab = [r for r in rows if r["language"] == "kab"][:3]; rep = [r for r in rows if r["language"] != "kab" and r.get("prompt_audio")][:1]
items = kab + rep
def gen(folder, delta=None):
    tts = serving.PhonemeBatchTTS.load(folder, device="cpu", tokenizer=str(SRC / "tokenizer.json"), n_bins=4006, max_frames=12)
    if delta is not None: acq.apply_delta(tts.flow, delta, +1.0)
    out = []
    for r in items:
        pa = r.get("prompt_audio") or r["audio"]
        v = tts.voice_latents(str(pa)); w = tts.generate([(r["ipa"], v)], seed=11)[0]
        out.append(np.asarray(w.detach().cpu() if hasattr(w, "detach") else w, dtype="float32").reshape(-1))
    return out
a = gen(DST); b = gen(SRC, st.load_file(str(DELTA))); c = gen(SRC)
chk = []
for r, x, y, z in zip(items, a, b, c):
    n = min(len(x), len(y)); nz = min(len(x), len(z))
    chk.append({"filename": r["filename"], "language": r["language"], "len_merged": len(x), "len_base_plus_delta": len(y),
                "max_abs_diff_merged_vs_base_plus_delta": float(np.abs(x[:n] - y[:n]).max()) if n else None,
                "max_abs_diff_merged_vs_mixed23": float(np.abs(x[:nz] - z[:nz]).max()) if nz else None})
ok = all(c_["len_merged"] == c_["len_base_plus_delta"] and c_["max_abs_diff_merged_vs_base_plus_delta"] is not None and c_["max_abs_diff_merged_vs_base_plus_delta"] < 1e-3 for c_ in chk)
differs = any((c_["max_abs_diff_merged_vs_mixed23"] or 0) > 1e-2 for c_ in chk)
meta["forward_equivalence_cpu"] = {"status": "PASS" if ok and differs else "FAIL", "max_frames": 12, "seed": 11, "rows": chk,
    "rule": "merged == Mixed23 + in-memory delta (max |diff| < 1e-3, same length) on every row, and merged != Mixed23 (sanity)"}
json.dump(meta, open(DST / "MERGED_FROM.json", "w"), indent=1)
print(json.dumps(meta["forward_equivalence_cpu"], indent=1))
