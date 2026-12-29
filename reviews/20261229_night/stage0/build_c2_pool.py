#!/usr/bin/env python3
"""C2 shootout pool builder (worker-side): D1-clean labeled donor+replay pools.

Per row (fail-closed; rejects counted in the receipt, never repaired):
  1. read wav -> mono -> convert_audio 24 kHz (trainer-identical path;
     UPB_TRIM_SILENCE unset, as in the pilot entries, so no edge trim).
  2. STIT speech_bounds measure: if trailing silence > 0.25 s, write a wav
     trimmed to speech_end + 0.1 s (D1-clean) and use it; else keep original.
  3. Mimi-encode the exact wav the trainer will encode -> n_lat frames.
  4. XLSR CTC forced alignment (STIT map_phones + viterbi_states, full
     target) -> frame-start remaining fractions via upbn.progress_labels.
     Unmapped phones / infeasible / incomplete alignments reject the row.
  5. acoustic_done[t] = 1 iff t >= ceil(speech_end_s / 0.08) (frame-start).
  6. Label arrays fitted to exactly n_lat frames; length mismatch > 1 vs
     the builder's own frame count rejects the row (collate re-checks +-1).

usage (worker, via cpu.sh):
  build_c2_pool.py --donor IN.jsonl --replay IN.jsonl --out-dir DIR
                   [--n-donor N] [--n-replay M] [--seed 23] [--model-dir D] [--pocket-root R]
Writes DIR/donor_labeled.jsonl, DIR/replay_labeled.jsonl, DIR/pool_receipt.json.
"""
import argparse, glob, hashlib, importlib.util, json, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
sys.path.insert(0, "/home/gabriele/upb")
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from stit.ctc_tail import map_phones, viterbi_states
from stit.phonetics import segment
from upbn import progress_labels as pl
from upbn import train as T
sys.path.insert(0, "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts")  # make_model's pocket root (default below)
from pocket_tts.data.audio_utils import convert_audio

torch.set_grad_enabled(False); torch.set_num_threads(4)
ap = argparse.ArgumentParser()
ap.add_argument("--donor", required=True); ap.add_argument("--replay", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--n-donor", type=int, default=0); ap.add_argument("--n-replay", type=int, default=0)
ap.add_argument("--seed", type=int, default=23)
ap.add_argument("--model-dir", default="/home/gabriele/fable-upb-staging/regression/upb_native/english24l")
ap.add_argument("--pocket-root", default="/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts")
a = ap.parse_args()

out = Path(a.out_dir); (out / "wav").mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("stit_sb_pool", "/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py")
sb = importlib.util.module_from_spec(spec); spec.loader.exec_module(sb)

home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))))
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
xmodel = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
_, mimi = T.make_model(a.model_dir, a.pocket_root, 1, torch.device("cpu"))

def slug(r, i):
    base = str(r.get("filename") or f"row{i}")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in base)

def fit_len(arr, n):
    arr = list(arr)
    if len(arr) > n: arr = arr[:n]
    while len(arr) < n: arr.append(arr[-1] if arr else 0.0)
    return arr

def process(rows, tag, stats):
    kept = []
    for i, r in enumerate(rows):
        fn = r.get("filename") or f"{tag}{i}"
        try:
            x, sr = sf.read(str(r["audio"]), dtype="float32", always_2d=True)
            wav = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1)[0].numpy()
            m = sb.measure(wav, 24000)
            if not m.get("speech_found"):
                stats["reject_no_speech"] += 1; continue
            end_s = float(m["speech_end_s_est"]); dur_s = len(wav) / 24000.0
            audio_path = str(r["audio"])
            if dur_s - end_s > 0.25:
                cut = int(min(len(wav), (end_s + 0.1) * 24000))
                audio_path = str(out / "wav" / (slug(r, i) + ".wav"))
                sf.write(audio_path, wav[:cut], 24000, subtype="FLOAT")
                wav = wav[:cut]; dur_s = len(wav) / 24000.0
                stats["trimmed_tail"] += 1
            lat = mimi.encode_to_latent(torch.from_numpy(wav)[None, None].float()).float().cpu()[0]
            n_lat = int(lat.shape[0])
            # labels from the exact wav above (24 kHz by construction), resampled to 16 kHz for CTC
            y = resample_poly(wav, 16000, 24000).astype("float32")
            words = [segment(w) for w in (r.get("ipa") or "").split()]
            phones = [p for w in words for p in w]
            phone_word = [j for j, w in enumerate(words) for _ in w]
            if not phones:
                stats["reject_empty"] += 1; continue
            mp = map_phones(phones, vocab)
            if mp["unmapped"]:
                stats["reject_unmapped"] += 1; continue
            logits = xmodel(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
            lp = torch.log_softmax(logits.float(), dim=-1).numpy()
            st_tok = viterbi_states(lp, mp["ids"], blank)
            if st_tok is None:
                stats["reject_viterbi"] += 1; continue
            st_phone = [mp["owner"][s] if s >= 0 else -1 for s in st_tok]
            try:
                rem = pl.remaining_fraction(st_phone, len(phones))
            except ValueError:
                stats["reject_labels"] += 1; continue
            if abs(len(rem) - n_lat) > 1:
                stats["reject_len_mismatch"] += 1; continue
            t0 = int(np.ceil(end_s / 0.08))
            done = [1.0 if t >= t0 else 0.0 for t in range(n_lat)]
            stats["kept"] += 1
            stats["done_positive_frames"] += int(sum(done))
            stats["done_rows_with_positive"] += int(sum(done) > 0)
            kept.append({**r, "audio": audio_path,
                         "progress_remaining": [round(float(v), 4) for v in fit_len(rem, n_lat)],
                         "acoustic_done": done})
        except Exception as e:
            stats[f"reject_error:{type(e).__name__}"] += 1
    return kept

rng = np.random.default_rng(a.seed)
def subset(path, n):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if n and n < len(rows):
        idx = sorted(rng.choice(len(rows), size=n, replace=False).tolist())
        rows = [rows[i] for i in idx]
    return rows

t0 = time.time()
stats = Counter()
donor = process(subset(a.donor, a.n_donor), "donor", stats)
replay = process(subset(a.replay, a.n_replay), "replay", stats)
for name, kept in (("donor_labeled.jsonl", donor), ("replay_labeled.jsonl", replay)):
    with open(out / name, "w") as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")
receipt = {"stats": dict(stats), "donor_kept": len(donor), "replay_kept": len(replay),
           "elapsed_s": round(time.time() - t0, 1),
           "stit_speech_bounds_sha256": hashlib.sha256(Path("/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py").read_bytes()).hexdigest(),
           "progress_labels_sha256": hashlib.sha256(Path("/home/gabriele/upb/upbn/progress_labels.py").read_bytes()).hexdigest()}
(out / "pool_receipt.json").write_text(json.dumps(receipt, indent=1))
print(json.dumps(receipt, indent=1))
