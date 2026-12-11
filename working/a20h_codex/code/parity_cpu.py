"""A20H CPU parity checks (no backbone): (1) HybridCPE with the zero lane == released UPB-23 seed1 encoder output, bitwise, on
every HO dev/train row WITHOUT a pharyngealised segment, and == the parent forward on base features for rows WITH one;
(2) a nonzero lane changes ONLY pharyngealised positions (other positions bitwise equal); (3) parameter counts;
(4) control-arm permutation statistics on the HO train rows (training-mode featurisation), eval mode = true flags.
usage: parity_cpu.py OUT.json"""
import json
import sys
from pathlib import Path

import torch

N = "/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
sys.path[:0] = [N, str(Path(__file__).resolve().parent)]
import safetensors.torch  # noqa: E402
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder  # noqa: E402
from hybrid_cpe import HybridCPE, PH  # noqa: E402

torch.set_grad_enabled(False)
INIT = Path("/home/gabriele/fable-upb-staging/checkpoints/20261201/bundles/UPB-23-seed1")
cfg = CPEConfig.from_json(json.loads((INIT / "cpe_config.json").read_text()))
st = safetensors.torch.load_file(str(INIT / "cpe_checkpoint.safetensors"))
ref = ContextualPhoneticEncoder.from_export(cfg, st).eval()
hyb = HybridCPE.from_base_export(cfg, st).eval()
D = Path("/home/gabriele/fable-upb-staging/regression/holdout_u3/data/ho")
rows = [json.loads(line) for f in ("dev.jsonl", "train.jsonl") for line in open(D / f)]
res = {"params_ref": ref.count_parameters(), "params_hybrid": hyb.count_parameters()}
res["param_ratio"] = res["params_hybrid"] / res["params_ref"]
n_plain = n_ph = bad_plain = bad_base = 0
for i in range(0, len(rows), 32):
    ch = rows[i:i + 32]
    texts = [r["ipa"] for r in ch]
    langs = [r.get("language") for r in ch]
    pk = ref.featurize_texts(texts, languages=langs)
    a = ref(pk["features"], pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
    b = hyb(pk["features"], pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
    f0 = pk["features"].clone()
    f0[..., PH] = 0
    c = ref(f0, pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
    for k in range(len(ch)):
        if bool(pk["features"][k, :, PH].sum() > 0):
            n_ph += 1
            bad_base += int(not torch.equal(b[k], c[k]))
        else:
            n_plain += 1
            bad_plain += int(not torch.equal(a[k], b[k]))
res.update(rows_without_ph=n_plain, rows_with_ph=n_ph, zero_lane_vs_released_mismatch=bad_plain,
           zero_lane_vs_parent_on_base_mismatch=bad_base)
# (2) a nonzero lane moves only pharyngealised positions
ch = [r for r in rows if "ˤ" in r["ipa"]][:16]
pk = hyb.featurize_texts([r["ipa"] for r in ch], languages=[r.get("language") for r in ch])
b0 = hyb(pk["features"], pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
g = torch.Generator().manual_seed(0)
hyb.lane_u.copy_(torch.randn(hyb.lane_u.shape, generator=g))
b2 = hyb(pk["features"], pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
hyb.lane_u.copy_(torch.zeros_like(hyb.lane_u))
moved = (b2 - b0).abs().sum(-1) > 0
res["nonzero_lane_moves_only_ph_positions"] = bool(torch.equal(moved, pk["features"][..., PH] > 0.5))
# (4) control-arm permutation over the HO train rows (training mode), determinism, eval mode uses true flags
perm = HybridCPE.from_base_export(cfg, st, perm_train=True).train()
tr = [json.loads(line) for line in open(D / "train.jsonl")]
same, nb = 0, 0
for i in range(0, len(tr), 64):
    texts = [r["ipa"] for r in tr[i:i + 64]]
    p1 = perm.featurize_texts(texts)
    p2 = perm.featurize_texts(texts)
    same += int(torch.equal(p1["features"], p2["features"]))
    nb += 1
res["perm_stats_two_passes"] = dict(perm.perm_stats)
res["perm_deterministic_batches"] = f"{same}/{nb}"
perm.eval()
pe = perm.featurize_texts([r["ipa"] for r in tr[:64]])
hy = hyb.featurize_texts([r["ipa"] for r in tr[:64]])
res["perm_eval_mode_uses_true_flags"] = bool(torch.equal(pe["features"], hy["features"]))
res["train_rows"] = len(tr)
res["train_rows_with_ph"] = sum(1 for r in tr if "ˤ" in r["ipa"])
res["train_langs"] = sorted({r.get("language") for r in tr})
json.dump(res, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
