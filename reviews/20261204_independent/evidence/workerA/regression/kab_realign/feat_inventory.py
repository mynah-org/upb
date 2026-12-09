"""Kabyle feature-inventory check (CPU, no GPU): what does the released UPB-23 encoder actually receive for the Kabyle
phones? (1) the encoder segmenter + 69-D feature vector of each target vs its twin; (2) which feature columns were ever
active in UPB-23 training (its atomic_vocab = the set of training segments, build_for_corpus); (3) first-layer weight
column norms (AdamW weight_decay 0: a never-active column keeps its random init); (4) encoder output distance at the
target segment for minimal word pairs, vs trained contrasts; (5) the lossy scoring segmenter (upb_iface phone_string /
edits.base_phone), which is NOT the encoder path. usage: feat_inventory.py OUT.json"""
import json, sys, collections, math
from pathlib import Path
S = Path.home() / "fable-upb-staging"
N = S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
sys.path[:0] = [str(N), str(S / "fable-experiments")]
import torch, safetensors.torch
from neon_cpe.phonetics import segment_utterance, segment_feature_vector, FEATURE_NAMES, SegmenterConfig
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
torch.set_grad_enabled(False); torch.set_num_threads(4)
B = S / "checkpoints/20261201/bundles/UPB-23-seed1"
cfg = CPEConfig.from_json(json.loads((B / "cpe_config.json").read_text()))
enc = ContextualPhoneticEncoder.from_export(cfg, safetensors.torch.load_file(str(B / "cpe_checkpoint.safetensors"))).eval()
seg = cfg.segmenter; ver = seg.feature_version
def fv(s, wi=False, wf=False): return segment_feature_vector(s, word_initial=wi, word_final=wf, version=ver)
def act(v): return [FEATURE_NAMES[i] for i, x in enumerate(v) if x > .5]
# (2) training feature activity
train_act = collections.Counter()
for s in cfg.atomic_vocab:
    for f in act(fv(s)): train_act[f] += 1
never = [f for f in FEATURE_NAMES if train_act[f] == 0 and f not in ("word_initial", "word_final")]
# (3) first-layer column norms
W = enc.feat_mlp[0].weight  # [d_enc, 69]
coln = {f: round(float(W[:, i].norm()), 3) for i, f in enumerate(FEATURE_NAMES)}
init_expect = math.sqrt(W.shape[0] / (3 * W.shape[1]))  # kaiming-uniform(a=sqrt5) column norm ~ sqrt(d_out/(3 d_in))
PAIRS = [("ðˤ", "ð"), ("sˤ", "s"), ("zˤ", "z"), ("tˤ", "t"), ("rˤ", "r"), ("ħ", "h"), ("ħ", "χ"), ("ʕ", "ħ"), ("ʕ", "h"), ("q", "k"), ("χ", "x"), ("ʁ", "ɣ")]
o = {"schema": "kab-feature-inventory/1", "encoder": str(B), "segmenter": seg.to_json(), "feature_dim": len(FEATURE_NAMES),
     "never_active_in_training": never, "init_column_norm_expected": round(init_expect, 3),
     "column_norms": {f: coln[f] for f in FEATURE_NAMES}, "pairs": {}}
for a, b in PAIRS:
    sa = [t.text for t in segment_utterance("a" + a + "a", seg)]; sb = [t.text for t in segment_utterance("a" + b + "a", seg)]
    va, vb = fv(sa[1]), fv(sb[1]) if len(sb) > 1 else None
    diff = sorted(set(act(va)) ^ set(act(vb)))
    o["pairs"][f"{a}|{b}"] = {"segments_a": sa, "segments_b": sb, "features_a": act(va), "features_b": act(vb), "differing_features": diff,
        "identical_vectors": va == vb, "differing_features_never_trained": [f for f in diff if f in never],
        "atomic_in_training": [a in cfg.atomic_vocab, b in cfg.atomic_vocab]}
# (4) encoder output distance at the target segment (minimal word pairs, Kabyle-like frames), null language
FR = ["a{}il", "i{}ur", "a{}u", "ja{}a"]
def out_at(word):
    toks = segment_utterance(word, seg); pk = enc.featurize_texts([word], languages=[None], device=torch.device("cpu"))
    y = enc(pk["features"], pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])[0]; return y[1]
def dist(a, b):
    d = []
    for f in FR:
        ya, yb = out_at(f.format(a)), out_at(f.format(b)); d.append(float((ya - yb).norm() / (0.5 * (ya.norm() + yb.norm()))))
    return round(sum(d) / len(d), 3)
REF = [("s", "z"), ("t", "d"), ("k", "ɡ"), ("x", "ɣ"), ("χ", "ʁ"), ("s", "ʃ"), ("t", "θ"), ("tʲ", "t"), ("kʼ", "k"), ("t", "tʰ")]
o["output_distance_relative"] = {f"{a}|{b}": dist(a, b) for a, b in PAIRS + REF}
o["output_distance_note"] = "||y_a - y_b|| / mean ||y|| at the consonant position, mean over 4 frames, null language; REF rows are contrasts present in training"
# (5) scoring-side segmenter
from upb_iface.ipa import phone_string
from upb_iface.edits import base_phone
o["lossy_scoring_segmenter"] = {p: {"phone_string": phone_string(p), "base_phone": base_phone(p)} for p in ("ðˤ", "sˤ", "zˤ", "tˤ", "rˤ", "ħ", "ʕ", "q", "χ", "ʁ")}
# Kabyle training rows: segments the encoder receives, unknown symbols
kab = [json.loads(l) for l in open(S / "run/kab1b/kab_train.jsonl")] if (S / "run/kab1b/kab_train.jsonl").exists() else []
segc, unk = collections.Counter(), collections.Counter()
for r in kab:
    for t in segment_utterance(r["ipa"], seg):
        segc[t.text] += 1
        if "unknown_symbol" in act(fv(t.text)): unk[t.text] += 1
o["kab_train_rows"] = len(kab)
o["kab_segments_not_in_training_inventory"] = {s: c for s, c in segc.most_common() if s not in cfg.atomic_vocab}
o["kab_segments_unknown_symbol"] = dict(unk)
json.dump(o, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print("never active in UPB-23 training:", never)
print("expected init column norm", round(init_expect, 3), "| pharyngealized", coln["pharyngealized"], "place_pharyngeal", coln["place_pharyngeal"], "| trained e.g. place_uvular", coln["place_uvular"], "voiced", coln["voiced"], "palatalized", coln["palatalized"], "ejective", coln["ejective"])
for k, v in o["pairs"].items(): print(k, "identical" if v["identical_vectors"] else "differ:", v["differing_features"], "untrained:", v["differing_features_never_trained"], "atomic", v["atomic_in_training"])
print("output distances", o["output_distance_relative"])
print("lossy", o["lossy_scoring_segmenter"])
print("kab segs not in inventory (top)", list(o["kab_segments_not_in_training_inventory"].items())[:30], "unknown", o["kab_segments_unknown_symbol"])
