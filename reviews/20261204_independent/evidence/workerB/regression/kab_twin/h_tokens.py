#!/usr/bin/env python3
"""Per-token dump of the ħ|h probe (layer 12, label-independent timing) on generated + real audio of a K1 evaluation,
for Kabyle rows AND replay rows (other languages; EXPLORATORY: the probe was validated on Kabyle speech only).
Logic copied from regression/kab_acq/kab_probe_score.py (unchanged scorer, same probe files); differences: only the
ħ|h pair, every language, per-token output, a permissive phone mapping for non-Kabyle IPA (stress marks dropped,
combining marks stripped) so replay rows can be aligned.
usage: h_tokens.py RESULTS.json OUT.jsonl --models m1,m2 [--threads 6]"""
import argparse, collections, glob, json, sys, unicodedata
from pathlib import Path
import numpy as np
HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"
sys.path.insert(0, str(HOME / "stit-integration/src")); sys.path.insert(0, str(K))
from stit.ctc_tail import expected_phones, viterbi_states
from kab_probe import LAYER, OK_FLAGS, position, to_ids

def simplify(p, voc):
    q = p.replace("ˈ", "").replace("ˌ", "")
    if q in voc or q.replace("ː", "") in voc: return q
    n = "".join(c for c in unicodedata.normalize("NFD", q) if not unicodedata.combining(c) and c not in "ʰʷʲˀ˩˥˧˨˦ː")
    return n if n else q

ap = argparse.ArgumentParser(); ap.add_argument("results", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
import soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
torch.set_grad_enabled(False); torch.set_num_threads(a.threads)
z = np.load(K / "probe_L12_neutral/probe_ħ_h_L12.npz"); mu, sd, w, b = z["mu"], z["sd"], z["w"], float(z["b"])
man = {}
for m in (HOME / "fable-upb-staging/run/kab1b/train.jsonl", HOME / "fable-upb-staging/run/kab1b/eval.jsonl"):
    for l in open(m, encoding="utf-8"):
        r = json.loads(l); man[r["filename"]] = r
res = json.loads(a.results.read_text(encoding="utf-8")); models = set(a.models.split(","))
jobs = []
for r in res.get("references", []):
    if "real_reference" in models: jobs.append(("real_reference", "reference", r["filename"], r.get("language", "kab"), r["ipa"], Path(r["audio"]), 0))
for r in res["records"]:
    if r["model"] in models: jobs.append((r["model"], r["role"], r["filename"], r["language"], r["ipa"], a.results.parent / r["file"], r["seed"]))
ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8")); blank = int(vocab.get("<pad>", 0))
voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc); model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
stats = collections.Counter(); out = open(a.out, "w", encoding="utf-8")
for n, (mname, role, fname, lang, ipa, path, seed) in enumerate(jobs):
    words = ipa.split(); row = man.get(fname)
    flags = row["ipa_flags"] if row is not None and "ipa_flags" in row and row["ipa"].split() == words else None
    phones, meta = [], []
    for wi, wd in enumerate(words):
        ph = expected_phones(wd); fl = flags[wi] if flags is not None and len(flags[wi]) == len(ph) else None
        for j, p in enumerate(ph):
            phones.append(p if lang == "kab" else simplify(p, voc)); meta.append((wd, position(j, len(ph)), None if fl is None else fl[j]))
    want = [j for j, p in enumerate(phones) if p.replace("ː", "") in ("h", "ħ")]
    if not want: continue
    stats["items"] += 1
    if not path.exists(): stats["audio_missing"] += 1; continue
    ids, owner, info = to_ids(phones, voc, neutral=True)
    if ids is None: stats["abstained_unmapped"] += 1; stats["unmapped:" + str(info.get("unmapped"))] += 1; continue
    x, sr = sf.read(str(path), dtype="float32", always_2d=True); x = x.mean(1)
    if len(x) < 0.2 * sr: stats["too_short"] += 1; continue
    if sr != 16000: x = resample_poly(x, 16000, sr).astype("float32")
    o = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
    lp = torch.log_softmax(o.logits[0].float(), -1).numpy(); vpath = viterbi_states(lp, ids, blank)
    if vpath is None: stats["abstained_alignment"] += 1; continue
    frames = {}
    for t, s in enumerate(vpath):
        if s >= 0: frames.setdefault(owner[s], []).append(t)
    H = o.hidden_states[LAYER][0].numpy(); T = H.shape[0]
    for j in want:
        sym = phones[j].replace("ː", ""); wd, pos, fl = meta[j]
        if fl is not None and fl not in OK_FLAGS: stats["flagged_not_scored"] += 1; continue
        fr = frames.get(j)
        if not fr or not 1 <= fr[len(fr) // 2] < T - 1: stats["unlocated"] += 1; continue
        c = fr[len(fr) // 2]; v = H[c - 1:c + 2].mean(0); s = float(((v - mu) / sd) @ w + b)
        out.write(json.dumps({"model": mname, "role": role, "filename": fname, "language": lang, "seed": seed,
            "speaker": (row or {}).get("speaker"), "word": wd, "phone": sym, "position": pos, "phone_index": j,
            "n_frames": len(fr), "score": round(s, 4), "judged_marked": s > 0}, ensure_ascii=False) + "\n")
        stats["tokens"] += 1
    if n % 100 == 0: print(n, len(jobs), dict(stats), flush=True)
out.close(); print(json.dumps(dict(stats), ensure_ascii=False)); print("H_TOKENS_DONE")
