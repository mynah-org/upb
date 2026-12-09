"""A30 registration probe (CPU, read-only): hash the original English 24L artifacts found in the local HF caches, compare
their tensor inventory with Mixed23 (shapes, mimi/codec tensors bit-identity, conditioner table), and record the
tokenizer type. Writes one JSON. usage: a30_register.py OUT.json"""
import hashlib
import json
import sys
from pathlib import Path

from safetensors import safe_open

H = Path.home()
HUB = H / "mynah-s2s/hf-v3/hub"
EN = HUB / "models--kyutai--pocket-tts/snapshots/db04f0e653473e5c7333c69686ac92b7460b0c1d/languages/english_2026-09_24l/model.safetensors"
EN_NVC_DIR = next((HUB / "models--kyutai--pocket-tts-without-voice-cloning/snapshots").glob("*/languages/english_2026-09_24l"))
M23 = H / "upb-remote-evacuation-20261129/upb-remote/hf_v3/model.safetensors"
CFG = H / "upb-remote-evacuation-20261129/upb-pocket-tts/pocket_tts/config/english_2026-09_24l.yaml"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def inv(p):
    with safe_open(str(p), "pt") as f:
        return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}


def tensor_sha(p, k):
    with safe_open(str(p), "pt") as f:
        t = f.get_tensor(k)
    return hashlib.sha256(t.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def main():
    out = {"schema": "a30-register/1", "files": {}}
    for name, p in [("en24l_voice_cloning", EN), ("en24l_no_voice_cloning", EN_NVC_DIR / "model.safetensors"),
                    ("en24l_tokenizer_json", EN_NVC_DIR / "tokenizer.json"), ("en24l_tokenizer_model", EN_NVC_DIR / "tokenizer.model"),
                    ("mixed23", M23), ("config_yaml", CFG)]:
        rp = Path(p).resolve()
        out["files"][name] = {"path": str(p), "resolved": str(rp), "exists": rp.exists(), "bytes": rp.stat().st_size if rp.exists() else None,
                              "sha256": sha(rp) if rp.exists() else None}
    out["upstream_revisions"] = {"pocket-tts snapshot": "db04f0e653473e5c7333c69686ac92b7460b0c1d",
                                 "pocket-tts-without-voice-cloning snapshot": EN_NVC_DIR.parts[-3],
                                 "config weights_path rev": "983151f13aaeab1b13c1e5e3c2c383d49a9edf3f",
                                 "config weights_path_without_voice_cloning rev": "e7205b6ee50e654a5ea19f0e9df2b0813b05e921",
                                 "config tokenizer rev": "00eac05ed3d16bdc3f6b5d598874019c34a89214"}
    a, b = inv(EN), inv(M23)
    out["inventory"] = {"en_tensors": len(a), "m23_tensors": len(b), "only_en": sorted(set(a) - set(b))[:40], "only_m23": sorted(set(b) - set(a))[:40],
                        "shape_mismatch": {k: [a[k], b[k]] for k in set(a) & set(b) if a[k][0] != b[k][0]}}
    mimi = [k for k in sorted(set(a) & set(b)) if k.startswith("mimi.")]
    same = [k for k in mimi if tensor_sha(EN, k) == tensor_sha(M23, k)]
    out["codec"] = {"mimi_tensors_common": len(mimi), "mimi_bit_identical": len(same), "differing_examples": [k for k in mimi if k not in same][:10]}
    tj = json.load(open(EN_NVC_DIR / "tokenizer.json"))
    out["tokenizer"] = {"model_type": tj.get("model", {}).get("type"), "vocab_size": len(tj.get("model", {}).get("vocab", []) or []),
                        "pre_tokenizer": (tj.get("pre_tokenizer") or {}).get("type")}
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("inventory", "codec", "tokenizer")}, indent=1, default=str)[:4000])
    print("A30_REGISTER_DONE")


if __name__ == "__main__":
    main()
