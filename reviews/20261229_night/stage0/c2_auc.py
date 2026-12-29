#!/usr/bin/env python3
"""C2 kill-(i) diagnostic: free-running progress-head accuracy vs clock baseline.

Per battery item: z_cond trajectory (capture diag npz) -> head remaining
fraction; CTC forced alignment of the generated wav -> ground-truth
frame-start remaining fraction (upbn.progress_labels). Clock baseline uses
the panel reference duration only. Reports MAE (head vs clock) and AUC for
content-complete detection (CTC remaining <= 0.05) with item bootstrap CIs.

usage (worker): c2_auc.py CAP_OUT_DIR A1_CKPT MANIFEST OUT.json
"""
import glob, importlib.util, json, random, statistics, sys
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
sys.path.insert(0, "/home/gabriele/upb")
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from stit.ctc_tail import map_phones, viterbi_states
from stit.phonetics import segment
from upbn import progress_labels as pl

torch.set_grad_enabled(False); torch.set_num_threads(4)
cap_dir, ckpt_path, man_path, out_path = sys.argv[1:5]
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
heads = ck["progress_heads"]
lin_p = torch.nn.Linear(len(heads["progress"]["weight"][0]), 1)
lin_p.weight.data = heads["progress"]["weight"]; lin_p.bias.data = heads["progress"]["bias"]
lin_e = torch.nn.Linear(len(heads["ending"]["weight"][0]), 1)
lin_e.weight.data = heads["ending"]["weight"]; lin_e.bias.data = heads["ending"]["bias"]

home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))))
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
xmodel = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
man = {json.loads(l)["filename"]: json.loads(l) for l in open(man_path) if l.strip()}

def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]; neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg: return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))

rows = []
for npz_path in sorted(glob.glob(f"{cap_dir}/diag/*.npz")):
    d = np.load(npz_path)
    if "z_cond" not in d: continue
    fn = Path(npz_path).stem.rsplit("__s", 1)[0]
    item = man.get(fn)
    if item is None: continue
    zc = torch.from_numpy(d["z_cond"].astype(np.float32))
    head_rem = torch.sigmoid(lin_p(zc)).squeeze(-1).numpy()
    end_logit = lin_e(zc).squeeze(-1).numpy()
    wavs = glob.glob(f"{cap_dir}/ev/wav/*{fn}*__s11.wav")
    if not wavs: continue
    x, sr = sf.read(wavs[0], dtype="float32", always_2d=True); x = x.mean(1)
    y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
    words = [segment(w) for w in (item.get("ipa") or "").split()]
    phones = [p for w in words for p in w]
    mp = map_phones(phones, vocab)
    if mp["unmapped"] or not phones: continue
    logits = xmodel(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
    lp = torch.log_softmax(logits.float(), dim=-1).numpy()
    st_tok = viterbi_states(lp, mp["ids"], blank)
    if st_tok is None: continue
    st_phone = [mp["owner"][s] if s >= 0 else -1 for s in st_tok]
    try:
        gt = pl.remaining_fraction(st_phone, len(phones))
    except ValueError:
        continue
    T = min(len(gt), len(head_rem))
    t_ref = max(1, int(round(float(item.get("duration") or 0) * 12.5)))
    clock_rem = np.clip(1.0 - np.arange(T) / t_ref, 0.0, 1.0)
    gt_t, hr_t, cr_t, el_t = gt[:T], head_rem[:T], clock_rem, end_logit[:T]
    done = (gt_t <= 0.05).astype(int)
    rows.append({"item": fn, "T": T,
                 "mae_head": float(np.mean(np.abs(hr_t - gt_t))),
                 "mae_clock": float(np.mean(np.abs(cr_t - gt_t))),
                 "auc_head": auc(list(1 - hr_t), list(done)),
                 "auc_clock": auc(list(1 - cr_t), list(done)),
                 "auc_ending": auc(list(torch.sigmoid(torch.from_numpy(el_t)).numpy()), list(done))})

def med(key):
    v = [r[key] for r in rows if r[key] is not None]
    return round(statistics.median(v), 4) if v else None

rng = random.Random(7)
def boot_ci(key_a, key_b):
    pairs = [(r[key_a], r[key_b]) for r in rows if r[key_a] is not None and r[key_b] is not None]
    if len(pairs) < 5: return None
    diffs = []
    for _ in range(2000):
        s = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        diffs.append(statistics.mean(a - b for a, b in s))
    diffs.sort()
    return [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs))], 4)]

summary = {"n_items": len(rows), "median_mae_head": med("mae_head"), "median_mae_clock": med("mae_clock"),
           "median_auc_head": med("auc_head"), "median_auc_clock": med("auc_clock"), "median_auc_ending": med("auc_ending"),
           "mae_diff_head_minus_clock_ci95": boot_ci("mae_head", "mae_clock"),
           "auc_diff_head_minus_clock_ci95": boot_ci("auc_head", "auc_clock")}
json.dump({"summary": summary, "rows": rows}, open(out_path, "w"), indent=1)
print(json.dumps(summary, indent=1))
