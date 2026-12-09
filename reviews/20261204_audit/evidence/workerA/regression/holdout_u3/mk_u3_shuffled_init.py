"""U3 shuffled-feature control: an --init-from directory that is the RELEASED UPB-23 seed1 encoder (weights copied
byte-for-byte, never modified) with its config switched to the existing negative-control arm
`contextual_shuffled_features` (neon_cpe.encoder: each segment is fed ANOTHER segment's 69-D feature vector).
The derangement uses the library's own build_feature_derangement(seed 20261201) over every segment key that occurs in
the realignment train/dev rows, the KR4 readout items and the released atomic vocabulary (both the stressed token and
its stress-free key, as build_for_corpus does), so no segment of these texts silently keeps its true vector.
Same steps / rows / LR as the held-out arm (data/ho): only the feature-to-phone mapping differs.
usage: mk_u3_shuffled_init.py OUT_DIR"""
import hashlib, json, shutil, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
from neon_cpe.phonetics import SegmenterConfig, segment_utterance, base_segment_key, build_feature_derangement
from neon_cpe.encoder import CPEConfig

out = Path(sys.argv[1])
if out.exists():
    raise SystemExit(f"{out} exists: refusing to overwrite")
B = S / "checkpoints/20261201/bundles/UPB-23-seed1"
c = json.loads((B / "cpe_config.json").read_text(encoding="utf-8"))
cfg = CPEConfig.from_json(c)
seg_cfg = cfg.segmenter
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
rows = rd(S / "regression/holdout_u3/data/ho/train.jsonl") + rd(S / "regression/holdout_u3/data/ho/dev.jsonl") \
    + rd(S / "data/kab_realign/train.jsonl") + rd(S / "run/kab1b/kab_eval.jsonl")
keys = set(cfg.atomic_vocab)
for r in rows:
    for t in segment_utterance(r["ipa"], seg_cfg):
        keys.add(t.text)
        keys.add(base_segment_key(t.text))
derang = build_feature_derangement(sorted(keys), seed=20261201)
assert all(a != b for a, b in derang.items())
c2 = dict(c)
c2["arm"] = "contextual_shuffled_features"
c2["shuffle_map"] = [list(x) for x in sorted(derang.items())]
out.mkdir(parents=True)
shutil.copyfile(B / "cpe_checkpoint.safetensors", out / "cpe_checkpoint.safetensors")
(out / "cpe_config.json").write_text(json.dumps(c2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(out / "cpe_checkpoint.safetensors") == sha(B / "cpe_checkpoint.safetensors")
CPEConfig.from_json(json.loads((out / "cpe_config.json").read_text(encoding="utf-8")))  # parses
info = {"source": str(B), "weights_sha256": sha(B / "cpe_checkpoint.safetensors"), "n_keys": len(keys), "seed": 20261201,
        "examples": {k: derang[k] for k in ("ðˤ", "ð", "zˤ", "z", "q", "k", "ħ", "h") if k in derang}}
(out / "SHUFFLED_FROM.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(info, ensure_ascii=False))
